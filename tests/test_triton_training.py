import pytest
import torch

from sparsity_lab.experiment import ExperimentConfig, TopKSparse
from sparsity_lab.study import TrainingTopK, configuration, parser, train_one


def test_training_device_and_eval_fallback():
    with pytest.raises(ValueError, match="requires CUDA"):
        configuration(parser().parse_args(["--device", "cpu", "--train-triton"]))
    x = torch.randn(2, 16, requires_grad=True)
    layer = TrainingTopK(0.25).eval()
    torch.testing.assert_close(layer(x), TopKSparse(0.25)(x), rtol=0, atol=0)
    with torch.no_grad():
        layer.train()
        torch.testing.assert_close(layer(x), TopKSparse(0.25)(x), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "width,fraction", [(1, 1), (3, 0.3), (17, 0.4), (256, 0.3), (1024, 0.1), (4096, 0.25)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_mask_and_gradient(width, fraction, dtype):
    pytest.importorskip("triton")
    torch.manual_seed(41)
    x = torch.randn(33, width, device="cuda", dtype=dtype)
    x[0].zero_()
    x[1].fill_(1)
    x[2:20].round_()
    x.requires_grad_()
    y = x.detach().clone().requires_grad_()
    grad = torch.randn_like(x)
    a, b = TopKSparse(fraction)(x), TrainingTopK(fraction)(y)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a.backward(grad)
    b.backward(grad)
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    assert not y.grad[0].count_nonzero()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("graph", [False, True])
def test_exact_optimizer_trajectory(graph):
    pytest.importorskip("triton")
    torch.manual_seed(2026)
    data = (
        torch.randn(51, 8, device="cuda"),
        torch.arange(51, device="cuda") % 10,
        torch.randn(11, 8, device="cuda"),
        torch.arange(11, device="cuda") % 10,
    )
    cfg = ExperimentConfig(
        input_dim=8,
        hidden_dims=[32, 17],
        epochs=4,
        batch_size=8,
        dropout=0.2,
        sparsity=0.3,
        train_graph=graph,
    )
    a, ref = train_one("toy", data, cfg, "cuda")
    b, candidate = train_one("toy", data, cfg, "cuda", train_triton=True)
    assert ref["curve"] == candidate["curve"]
    assert ref["layer_active"] == candidate["layer_active"]
    for key, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kernel_limit_only_applies_to_topk():
    with pytest.raises(ValueError, match="4096"):
        configuration(parser().parse_args(["--device", "cuda", "--train-triton", "--hidden-dims", "4097"]))
    dense = parser().parse_args(
        ["--device", "cuda", "--train-triton", "--hidden-dims", "4097", "--sparsity", "1"]
    )
    assert configuration(dense)["triton"] is None
