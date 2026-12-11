import numpy as np
import pytest
import torch

from sparsity_lab.experiment import (
    ExperimentConfig,
    ResearchNet,
    TopKSparse,
    check_training_batch,
    keep_count,
)
from sparsity_lab.study import activation_layers, effective_macs, fold, make_act, measure, numpy_inference

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("fraction", [0.01, 0.5, 1.0])
def test_exact_positive_topk(device, dtype, fraction):
    values = [[4, 3, 3, 3], [-1, 0, -1, 0], [0, 0, 1, 0], [2, 2, 2, 2]]
    x = torch.tensor(values, dtype=dtype, device=device).reshape(2, 2, 4).requires_grad_()
    k = max(1, int(fraction * 4))
    ref = np.zeros((4, 4), np.float32)
    for r, row in enumerate(values):
        for i in sorted(range(4), key=lambda i: -row[i])[:k]:
            ref[r, i] = max(row[i], 0)
    ref = ref.reshape(2, 2, 4)
    result = TopKSparse(fraction)(x)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result.detach().float().cpu().numpy(), ref)
    np.testing.assert_array_equal(make_act(fraction)(np.array(values).reshape(2, 2, 4)), ref)
    np.testing.assert_array_equal(make_act(fraction)(np.array(values[0])), ref[0, 0])
    result.sum().backward()
    assert torch.equal(x.grad, (result > 0).to(dtype))


@pytest.mark.parametrize("invalid", [0, -0.5, float("nan"), float("inf"), 1.01])
def test_invalid_fraction(invalid):
    for fn in [TopKSparse, make_act]:
        with pytest.raises(ValueError):
            fn(invalid)


def test_legacy_and_narrow():
    assert ExperimentConfig(sparsity=0).sparsity == 1
    assert keep_count(100, 0.29) == 29
    assert keep_count(3, 0.6) == 1
    assert TopKSparse(0.01)(torch.tensor([2.0])).item() == 2
    with pytest.raises(ValueError):
        keep_count(0, 0.5)
    with pytest.raises(ValueError, match="BatchNorm"):
        check_training_batch(13, 4)
    check_training_batch(14, 4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden_dims": []},
        {"hidden_dims": [2.5]},
        {"lr": float("nan")},
        {"dropout": 1.0},
        {"batch_size": 1},
        {"sparsity": True},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ExperimentConfig(**kwargs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("width", [256, 512, 1024])
def test_quantized_ties_repeat(device, width):
    x = torch.arange(width, device=device).remainder(4).to(torch.bfloat16)
    expected = make_act(0.3)(x.float().cpu().numpy())
    act = TopKSparse(0.3)
    for _ in range(3):
        np.testing.assert_array_equal(act(x).float().cpu().numpy(), expected)
    assert np.count_nonzero(expected) == int(0.3 * width)


def test_mac_floor():
    cfg = ExperimentConfig()
    assert effective_macs(cfg, [0, 0, 0]) == (300288, 200704)
    assert effective_macs(cfg, [1, 1, 1]) == (300288, 300288)
    assert effective_macs(cfg, [0.5, 0, 0.25]) == (300288, 233792)
    for invalid in [[1], [0, 0, 2], [1, 1, float("nan")]]:
        with pytest.raises(ValueError):
            effective_macs(cfg, invalid)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fraction", [1.0, 0.3, 0.01])
def test_fold_and_measure(device, fraction):
    torch.manual_seed(4)
    cfg = ExperimentConfig(input_dim=8, hidden_dims=[16, 9], output_dim=3, sparsity=fraction)
    model = ResearchNet(cfg).to(device)
    x = torch.randn(13, 8, device=device)
    model(x)  # update BatchNorm
    model.eval()
    ref = model(x).detach()
    labels = ref.argmax(1)
    model.train()
    model.network[1].eval()
    acc, activity = measure(model, x, labels, batch=5)
    assert acc == 1
    assert model.training
    assert all(0 <= a <= keep_count(w, fraction) / w for a, w in zip(activity, cfg.hidden_dims, strict=True))
    assert model.count_active_neurons(x) == pytest.approx(np.average(activity, weights=cfg.hidden_dims))
    assert not model.network[1].training
    for gather in (False, True):
        predict = numpy_inference(fold(model.eval()), fraction, gather)
        actual = np.stack([predict(row) for row in x.cpu().numpy()])
        np.testing.assert_allclose(actual, ref.cpu().numpy(), rtol=1e-4, atol=1e-5)
    model.train()
    for fail in [lambda: measure(model, x[:, :-1], labels), lambda: model.count_active_neurons(x[:, :-1])]:
        with pytest.raises(RuntimeError):
            fail()
        assert model.training
        assert all(not a._forward_hooks for a in activation_layers(model))
    with pytest.raises(ValueError):
        measure(model, x, labels[:-1])
