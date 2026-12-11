"""Optional Triton kernels. Imported only when explicitly enabled on CUDA."""

import torch
import triton
import triton.language as tl

GUARD_GAP = 5e-5


@triton.jit
def _positive_topk(
    X,
    Y,
    INDICES,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    TOP: tl.constexpr,
    COMPACT: tl.constexpr,
    MASK_ONLY: tl.constexpr,
    SCALE,
    SHIFT,
    AFFINE: tl.constexpr,
    ALERT,
    GAP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    raw = tl.load(X + offset, mask=col < WIDTH, other=0.0).to(tl.float32)
    if AFFINE:
        scale = tl.load(SCALE + col, mask=col < WIDTH, other=0.0)
        shift = tl.load(SHIFT + col, mask=col < WIDTH, other=0.0)
        raw = tl.fma(raw, scale, shift)
    values = tl.maximum(0.0, raw)
    # tl.topk needs a power of two. Use its sorted prefix to find the exact kth value.
    prefix = tl.topk(values, TOP)
    cutoff = tl.max(tl.where(tl.arange(0, TOP) == K - 1, prefix, 0.0), axis=0)
    above = values > cutoff
    equal = values == cutoff
    remaining = K - tl.sum(above.to(tl.int32), axis=0)
    rank = tl.cumsum(equal.to(tl.int32), axis=0)
    keep = above | (equal & (rank <= remaining))
    if GAP > 0:
        # Detect close positive cutoffs across every row and layer of this batch.
        rejected = tl.max(tl.where(keep, 0.0, values), axis=0)
        close = (rejected > 0.0) & (cutoff - rejected <= GAP * tl.maximum(1.0, cutoff))
        tl.atomic_or(ALERT, 1, mask=close, sem="relaxed")
    if MASK_ONLY:
        tl.store(Y + offset, keep & (values > 0), mask=col < WIDTH)
    elif COMPACT:
        selected = keep & (col < WIDTH)
        slots = tl.cumsum(selected.to(tl.int32), axis=0) - 1
        write = selected & (slots >= 0) & (slots < K)
        tl.store(Y + row * K + slots, values, mask=write)
        tl.store(INDICES + row * K + slots, col, mask=write)
    else:
        tl.store(Y + offset, tl.where(keep, values, 0.0), mask=col < WIDTH)


def _check(x, k):
    if not x.is_cuda or x.ndim != 2 or not x.is_contiguous() or x.requires_grad:
        raise ValueError("Expected contiguous 2-D CUDA inference input")
    width = x.shape[1]
    if not 1 <= k <= width <= 4096 or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Expected 1 <= k <= width <= 4096 and float16, bfloat16 or float32")
    return width


def positive_topk(x, k):
    """Exactly k slots, stable on positive ties, for finite CUDA inference inputs."""
    width = _check(x, k)
    if k == width or x.numel() == 0:
        return x.relu()
    out = torch.empty_like(x)
    block = triton.next_power_of_2(width)
    top = max(2, triton.next_power_of_2(k))
    with torch.cuda.device(x.device):
        _positive_topk[(len(x),)](
            x,
            out,
            None,
            width,
            k,
            block,
            top,
            False,
            False,
            None,
            None,
            False,
            None,
            0.0,
            num_warps=1 if block <= 256 else 4,
        )
    return out


def positive_mask(x, k):
    """Return only selected positive slots. Zeros have zero ReLU derivative."""
    width = _check(x, k)
    if k == width or x.numel() == 0:
        return x > 0
    mask = torch.empty_like(x, dtype=torch.bool)
    block = triton.next_power_of_2(width)
    top = max(2, triton.next_power_of_2(k))
    with torch.cuda.device(x.device):
        _positive_topk[(len(x),)](
            x,
            mask,
            None,
            width,
            k,
            block,
            top,
            False,
            True,
            None,
            None,
            False,
            None,
            0.0,
            num_warps=1 if block <= 256 else 4,
        )
    return mask


def compact_topk(x, k, affine=None, *, alert=None):
    """Pack k slots per finite row in ascending feature order, including zero padding."""
    width = _check(x, k)
    if alert is not None and (
        alert.device != x.device or alert.dtype != torch.int32 or alert.ndim != 0 or x.dtype != torch.float32
    ):
        raise ValueError("Expected a scalar int32 alert on the FP32 input device")
    scale = shift = None
    if affine is not None:
        if (
            len(affine) != 2
            or x.dtype != torch.float32
            or any(
                v.device != x.device
                or v.shape != (width,)
                or v.dtype != x.dtype
                or not v.is_contiguous()
                or v.requires_grad
                for v in affine
            )
        ):
            raise ValueError("Expected two contiguous FP32 affine vectors matching the CUDA input")
        scale, shift = affine
    values = x.new_empty((len(x), k))
    indices = torch.empty_like(values, dtype=torch.int32)
    block = max(2, triton.next_power_of_2(width))
    top = max(2, triton.next_power_of_2(k))
    if len(x):
        with torch.cuda.device(x.device):
            _positive_topk[(len(x),)](
                x,
                values,
                indices,
                width,
                k,
                block,
                top,
                True,
                False,
                scale,
                shift,
                affine is not None,
                alert,
                GUARD_GAP if alert is not None else 0.0,
                num_warps=1 if block <= 256 else 4,
            )
    return values, indices


@triton.jit
def _indexed_linear(
    V,
    INDICES,
    WT,
    B,
    Y,
    K: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for start in range(0, K, BK):
        slot = start + tl.arange(0, BK)
        value = tl.load(V + row * K + slot, mask=slot < K, other=0.0).to(tl.float32)
        idx = tl.load(INDICES + row * K + slot, mask=slot < K, other=0)
        tl.device_assert((idx >= 0) & (idx < D), "compact index out of bounds")
        valid = (value != 0) & (idx >= 0) & (idx < D)
        offsets = idx[:, None].to(tl.int64) * N + col[None, :]
        weights = tl.load(WT + offsets, mask=valid[:, None] & (col[None, :] < N), other=0.0)
        acc += tl.sum(weights.to(tl.float32) * value[:, None], axis=0)
    bias = tl.load(B + col, mask=col < N, other=0.0)
    tl.store(Y + row * N + col, acc + bias, mask=col < N)


def indexed_linear(values, indices, wt, bias):
    """Read selected weight rows directly, without a batch × k × output temporary."""
    tensors = (values, indices, wt, bias)
    if not values.is_cuda or any(
        t.device != values.device or not t.is_contiguous() or t.requires_grad for t in tensors
    ):
        raise ValueError("Expected contiguous CUDA inference tensors on the same device")
    if (
        values.ndim != 2
        or indices.shape != values.shape
        or indices.dtype != torch.int32
        or wt.ndim != 2
        or bias.shape != (wt.shape[1],)
        or not 0 < values.shape[1] <= wt.shape[0]
        or values.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or wt.dtype != values.dtype
        or bias.dtype != values.dtype
        or not wt.shape[1]
    ):
        raise ValueError("Mismatched shapes or dtypes for indexed linear")
    batch, k = values.shape
    d, n = wt.shape
    out = values.new_empty((batch, n))
    tile = 16 if n <= 16 else 64
    if batch:
        with torch.cuda.device(values.device):
            _indexed_linear[(batch, triton.cdiv(n, tile))](
                values, indices, wt, bias, out, k, d, n, 32, tile, num_warps=2 if tile == 16 else 4
            )
    return out
