import pytest
import torch

from sparsity_lab.experiment import ExperimentConfig, ResearchNet
from sparsity_lab.inference import capture, compact_forward, triton_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize(
    "batch,width,k,n",
    [(1, 1, 1, 1), (7, 17, 17, 10), (32, 256, 25, 128), (129, 513, 154, 33), (2, 4096, 127, 10)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_compact_selection_and_product(batch, width, k, n, dtype):
    pytest.importorskip("triton")
    from sparsity_lab.spark_kernels import compact_topk, indexed_linear

    torch.manual_seed(10)
    x = torch.randn(batch, width, device="cuda", dtype=dtype)
    x[::2].round_()
    x[0].fill_(1)
    if batch > 1:
        x[1].fill_(-1)
    values, idx = compact_topk(x, k)
    ref = x.relu().argsort(dim=1, stable=True, descending=True)[:, :k].sort().values
    assert torch.equal(idx.long(), ref)
    assert torch.equal(values, x.relu().gather(1, ref))
    wt = torch.randn(width, n, device="cuda", dtype=dtype) / width**0.5
    bias = torch.randn(n, device="cuda", dtype=dtype)
    expected = torch.bmm(values.double()[:, None, :], wt.double()[ref]).squeeze(1) + bias.double()
    actual = indexed_linear(values, idx, wt, bias)
    tol = 1e-5 if dtype == torch.float32 else torch.finfo(dtype).eps
    torch.testing.assert_close(actual, expected.to(dtype), rtol=tol, atol=tol)
    with pytest.raises(ValueError):
        indexed_linear(values, idx.long(), wt, bias)


@pytest.mark.parametrize("batch", [1, 32, 128])
@torch.inference_mode()
def test_unfolded_graph_parity(batch):
    pytest.importorskip("triton")
    torch.manual_seed(6)
    model = ResearchNet(ExperimentConfig(sparsity=0.3)).cuda().eval()
    x = torch.randn(batch, 784, device="cuda")
    exact = triton_model(model)
    direct = compact_forward(model)
    with pytest.raises(ValueError, match="Expected Linear"):
        compact_forward(ResearchNet(ExperimentConfig()).cuda().eval())
    replay = capture(exact, x)
    compact = capture(direct, x)
    for _ in range(3):
        x.normal_()
        ref = model(x)
        assert torch.equal(ref, exact(x))
        assert torch.equal(ref, replay(x))
        torch.testing.assert_close(compact(x), direct(x), rtol=0, atol=0)
        torch.testing.assert_close(compact(x), ref, atol=1e-5, rtol=1e-4)
