"""Optional Triton inference kernels. Imported only when explicitly enabled on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _positive_topk(X, Y, WIDTH: tl.constexpr, K: tl.constexpr,
                   BLOCK: tl.constexpr, TOP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    values = tl.maximum(0.0, tl.load(X + offset, mask=col < WIDTH, other=0.0).to(tl.float32))
    # tl.topk needs a power of two. Use its sorted prefix to find the exact kth value.
    prefix = tl.topk(values, TOP)
    cutoff = tl.max(tl.where(tl.arange(0, TOP) == K - 1, prefix, 0.0), axis=0)
    above = values > cutoff
    equal = values == cutoff
    remaining = K - tl.sum(above.to(tl.int32), axis=0)
    rank = tl.cumsum(equal.to(tl.int32), axis=0)
    keep = above | (equal & (rank <= remaining))
    tl.store(Y + offset, tl.where(keep, values, 0.0), mask=col < WIDTH)


def positive_topk(x, k):
    """Exactly k slots, stable on positive ties, for finite CUDA inference inputs."""
    if not x.is_cuda or x.ndim != 2 or not x.is_contiguous() or x.requires_grad:
        raise ValueError("Expected contiguous 2-D CUDA inference input")
    width = x.shape[1]
    if not 1 <= k <= width <= 4096 or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Expected 1 <= k <= width <= 4096 and float16, bfloat16 or float32")
    if k == width or x.numel() == 0:
        return x.relu()
    out = torch.empty_like(x)
    block = triton.next_power_of_2(width)
    top = max(2, triton.next_power_of_2(k))
    with torch.cuda.device(x.device):
        _positive_topk[(len(x),)](x, out, width, k, block, top, num_warps=1 if block <= 256 else 4)
    return out
