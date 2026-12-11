"""Inference variants for the same trained network. All selection uses the last axis."""

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

from sparsity_lab.experiment import TopKSparse, keep_count
from sparsity_lab.study import fold, make_act


def folded_tensors(model):
    device = next(model.parameters()).device
    return [(torch.as_tensor(w, device=device), torch.as_tensor(b, device=device)) for w, b in fold(model)]


class LegacyThreshold(torch.nn.Module):
    """Original v2 activation for the unmodified, unfolded inference control."""

    def __init__(self, fraction):
        super().__init__()
        self.fraction = fraction

    def forward(self, x):
        x = x.relu()
        k = max(1, int(x.shape[-1] * self.fraction))
        threshold = x.topk(k, dim=-1).values[:, -1:].detach()
        return x * (x >= threshold).float()


def legacy_model(model):
    result = deepcopy(model)
    for i, module in enumerate(result.network):
        if isinstance(module, TopKSparse):
            result.network[i] = LegacyThreshold(module.sparsity)
    return result.eval()


def triton_model(model):
    """Keep the original linear and normalization kernels, replacing only top-k."""
    from sparsity_lab.spark_kernels import positive_topk

    class Activation(torch.nn.Module):
        def __init__(self, fraction):
            super().__init__()
            self.fraction = fraction

        def forward(self, x):
            return positive_topk(x, keep_count(x.shape[-1], self.fraction))

    result = deepcopy(model)
    for i, module in enumerate(result.network):
        if isinstance(module, TopKSparse):
            result.network[i] = Activation(module.sparsity)
    return result.eval()


def compact_forward(model, *, fuse_norm=False):
    """Compact CUDA products with optional FP32 eval BatchNorm in the selection kernel."""
    from sparsity_lab.spark_kernels import compact_topk, indexed_linear

    if model.training:
        raise ValueError("Compact inference requires eval mode")
    block = (torch.nn.Linear, torch.nn.BatchNorm1d, TopKSparse, torch.nn.Dropout)
    expected = block * len(model.config.hidden_dims) + (torch.nn.Linear,)
    if tuple(type(m) for m in model.network) != expected:
        raise ValueError("Expected Linear, BatchNorm, TopK and Dropout blocks with a linear head")
    model = deepcopy(model).eval()
    linears = [m for m in model.network if isinstance(m, torch.nn.Linear)]
    norms = [m for m in model.network if isinstance(m, torch.nn.BatchNorm1d)]
    first = linears[0]
    stages = []
    for norm, layer in zip(norms, linears[1:], strict=True):
        affine = None
        if fuse_norm:
            if not norm.affine or not norm.track_running_stats or norm.training:
                raise ValueError(
                    "Fused normalization requires eval BatchNorm with affine and running statistics"
                )
            if norm.weight.dtype != torch.float32:
                raise ValueError("Fused normalization requires FP32")
            scale = norm.weight.detach() * torch.rsqrt(norm.running_var + norm.eps)
            shift = torch.addcmul(norm.bias.detach(), norm.running_mean, scale, value=-1)
            affine = (scale, shift)
        stages.append(
            (
                None if fuse_norm else norm,
                affine,
                keep_count(layer.in_features, model.config.sparsity),
                layer.weight.detach().t().contiguous(),
                layer.bias.detach(),
            )
        )

    def forward(x, *, alert=None):
        x = first(x)
        for norm, affine, k, wt, bias in stages:
            if norm is not None:
                x = norm(x)
            values, indices = compact_topk(x, k, affine, alert=alert)
            # Drop the previous storage before allocating the next projection or normalizing it.
            del x
            x = indexed_linear(values, indices, wt, bias)
            del values, indices
        return x

    return forward


class GuardedCompact:
    """Eager-only FP32 ablation. Near cutoffs rerun the full batch at its original shape."""

    def __init__(self, compact, reference):
        self.compact = compact
        self.reference = reference
        self.fallbacks = 0

    def __call__(self, x):
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("Guarded inference requires eager execution")
            alert = torch.zeros((), device=x.device, dtype=torch.int32)
            result = self.compact(x, alert=alert)
            if alert.item():
                self.fallbacks += 1
                del result
                return self.reference(x)
            return result


def select(h, count, method):
    """Return a dense activation. Only legacy deliberately retains positive ties."""
    h = h.relu()
    if count == h.shape[-1]:
        return h
    if method == "sort":
        idx = h.argsort(dim=-1, descending=True, stable=True)[..., :count]
        return torch.zeros_like(h).scatter_(-1, idx, h.gather(-1, idx))
    cutoff = h.topk(count, dim=-1).values[..., -1:]
    if method == "legacy":
        return h * (h >= cutoff).float()
    if method != "threshold":
        raise ValueError(f"Unknown activation method {method}")
    above = h > cutoff
    equal = h == cutoff
    remaining = count - above.sum(dim=-1, keepdim=True, dtype=torch.int32)
    keep = above | (equal & (equal.cumsum(-1, dtype=torch.int32) <= remaining))
    return torch.where(keep, h, 0)


def dense_forward(layers, fraction, method="sort"):
    counts = [keep_count(w.size(0), fraction) for w, _ in layers[:-1]]
    if method == "legacy":
        counts = [max(1, int(w.size(0) * fraction)) for w, _ in layers[:-1]]
    if method == "triton":
        from sparsity_lab.spark_kernels import positive_topk as activate
    else:

        def activate(h, count):
            return select(h, count, method)

    def forward(x):
        for (w, b), count in zip(layers[:-1], counts, strict=True):
            x = activate(F.linear(x, w, b), count)
        return F.linear(x, *layers[-1])

    return forward


def indexed_forward(layers, fraction):
    """Gather k weight rows per example. Slots beyond the positive count contain zeros."""
    transposed = [(w.t().contiguous(), b, keep_count(w.size(1), fraction)) for w, b in layers[1:]]

    def forward(x):
        h = F.linear(x, *layers[0])
        for wt, bias, count in transposed:
            h = h.relu()
            idx = h.argsort(dim=-1, descending=True, stable=True)[:, :count]
            values = h.gather(1, idx)
            h = torch.bmm(values.unsqueeze(1), wt[idx]).squeeze(1) + bias
        return h

    return forward


def input_skip(layers, fraction, background):
    """Skip raw black pixels after absorbing their normalized offset into layer one."""
    (w, b), *rest = layers
    wt = np.ascontiguousarray(w.T)
    offset = np.float32(background)
    shifted = (b.astype(np.float64) + offset * w.sum(axis=1, dtype=np.float64)).astype(np.float32)
    act = make_act(fraction)

    def forward(x):
        idx = np.flatnonzero(x != offset)
        h = act((x[idx] - offset) @ wt[idx] + shifted)
        for weight, bias in rest[:-1]:
            h = act(weight @ h + bias)
        return rest[-1][0] @ h + rest[-1][1]

    return forward


def capture(forward, buffer):
    """Capture on a side stream. The caller fills the same input buffer before each replay."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            forward(buffer)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = forward(buffer)

    def replay(x):
        if x is not buffer:
            raise ValueError("Graph replay requires the captured input buffer")
        graph.replay()
        return output

    return replay
