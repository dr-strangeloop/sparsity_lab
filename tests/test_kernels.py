import pytest
import torch

from sparsity_lab.experiment import TopKSparse, keep_count

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize(
    "width,fraction",
    [
        (3, 0.1),
        (17, 0.3),
        (128, 0.1),
        (256, 0.3),
        (512, 0.5),
        (1024, 0.1),
        (2048, 0.3),
        (4096, 0.1),
    ],
)
def test_fused_positive_ties(width, fraction):
    pytest.importorskip("triton")
    from sparsity_lab.spark_kernels import positive_topk

    rng = torch.Generator(device="cuda").manual_seed(1234)
    x = torch.randn(67, width, device="cuda", generator=rng)
    x[0].zero_()
    x[1].fill_(0.33)
    x[2:34].round_()
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        data = x.to(dtype)
        actual = positive_topk(data, keep_count(width, fraction))
        torch.testing.assert_close(actual, TopKSparse(fraction)(data), rtol=0, atol=0)
