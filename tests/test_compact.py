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


@pytest.mark.parametrize("width,k", [(1, 1), (7, 3), (127, 11), (256, 76), (513, 154)])
@torch.inference_mode()
def test_affine_selection(width, k):
    pytest.importorskip("triton")
    from sparsity_lab.spark_kernels import compact_topk

    torch.manual_seed(54)
    raw = torch.randint(-4, 5, (21, width), device="cuda").float()
    scale = torch.randint(-4, 5, (width,), device="cuda").float() / 4
    shift = torch.randint(-4, 5, (width,), device="cuda").float() / 4
    expected = compact_topk(raw * scale + shift, k)
    actual = compact_topk(raw, k, (scale, shift))
    for left, right in zip(expected, actual, strict=True):
        assert torch.equal(left, right)
    with pytest.raises(ValueError, match="affine"):
        compact_topk(raw, k, (scale, shift[:-1]))
    with pytest.raises(ValueError, match="affine"):
        compact_topk(raw, k, (scale.cpu(), shift))


@torch.inference_mode()
def test_fused_normalization_and_capture():
    pytest.importorskip("triton")
    torch.manual_seed(333)
    model = ResearchNet(ExperimentConfig(input_dim=32, hidden_dims=[64, 31, 17], sparsity=0.3)).cuda().eval()
    for layer in model.network:
        if isinstance(layer, torch.nn.BatchNorm1d):
            layer.running_mean.normal_()
            layer.running_var.uniform_(0.5, 2.0)
            layer.weight.uniform_(-2, 2)
            layer.bias.normal_()
    x = torch.randn(29, 32, device="cuda")
    run = compact_forward(model, fuse_norm=True)
    replay = capture(run, x)
    for _ in range(3):
        x.normal_()
        torch.testing.assert_close(run(x), model(x), atol=1e-5, rtol=1e-4)
        assert torch.equal(run(x), replay(x))
    with pytest.raises(ValueError, match="FP32"):
        compact_forward(model.half(), fuse_norm=True)
    model.network[1] = torch.nn.BatchNorm1d(64, affine=False).cuda().eval()
    with pytest.raises(ValueError, match="affine"):
        compact_forward(model.float(), fuse_norm=True)


@torch.inference_mode()
def test_compact_paired_report_includes_tail():
    pytest.importorskip("triton")
    from argparse import Namespace

    from sparsity_lab.benchmark import cuda_benchmark

    torch.manual_seed(6)
    model = ResearchNet(ExperimentConfig(input_dim=16, hidden_dims=[32, 16], sparsity=0.3)).cuda().eval()
    args = Namespace(direct=True, graphs=True, triton=True, warmup=2, blocks=2, samples=3)
    r = cuda_benchmark(model, torch.randn(13, 4, 4).transpose(1, 2), 4, args)
    assert all(check["examples"] == 13 for check in r["checks"].values())
    for suffix in ("", "_graph"):
        method = r["timings"]["triton_compact_bn" + suffix]
        assert "vs_fused_dense" in method and "vs_compact" in method


@torch.inference_mode()
def test_fused_exact_tie_order_through_network():
    pytest.importorskip("triton")
    cfg = ExperimentConfig(input_dim=8, hidden_dims=[8], output_dim=8, sparsity=0.25)
    model = ResearchNet(cfg).cuda().eval()
    for layer in model.network:
        if isinstance(layer, torch.nn.Linear):
            layer.weight.copy_(torch.eye(8, device="cuda"))
            layer.bias.zero_()
    x = torch.ones((7, 8), device="cuda")
    output = compact_forward(model, fuse_norm=True)(x)
    assert torch.equal(output > 0, (torch.arange(8, device="cuda") < 2).expand_as(x))
    torch.testing.assert_close(output, model(x), atol=1e-5, rtol=1e-4)
