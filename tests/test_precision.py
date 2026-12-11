from argparse import Namespace

import pytest
import torch

from sparsity_lab.experiment import ExperimentConfig, ResearchNet
from sparsity_lab.precision import (
    accuracy_changes,
    check_reference,
    forwards,
    measure_precision,
    reduce_precision,
)


def test_precision_flips_and_invalid_values():
    fp32 = torch.eye(3)
    bf16 = fp32.roll(1, 1)
    quality = accuracy_changes(fp32, bf16, torch.tensor([0, 2, 1]))
    assert quality["lost"] == quality["gained"] == 1
    assert quality["changed_predictions"] == 3
    assert quality["delta_pp"] == 0
    with pytest.raises(ValueError, match="paired"):
        accuracy_changes(fp32, bf16[:-1], torch.arange(3))
    bf16[0, 1] = torch.inf
    with pytest.raises(FloatingPointError):
        accuracy_changes(fp32, bf16, torch.arange(3))


@torch.inference_mode()
def test_cast_preserves_reference_and_columns():
    model = ResearchNet(ExperimentConfig(input_dim=3, hidden_dims=[8], sparsity=0.3))
    with pytest.raises(ValueError, match="evaluation"):
        forwards(model)
    model.eval()
    model.columns = [0, 2, 4]
    x = torch.randn(11, 6)
    baseline = model(x[:, model.columns])
    labels = baseline.argmax(1)
    check_reference(model, x, labels, {"evaluation_samples": 11, "final_acc": 1.0})
    with pytest.raises(ValueError, match="FP32 final"):
        check_reference(model, x, labels, {"evaluation_samples": 11, "final_acc": 0.0})
    methods = forwards(model)
    assert torch.equal(methods["fp32"](x), baseline)
    assert methods["bf16"](x).dtype == torch.float32
    assert torch.equal(methods["fp32"](x), baseline)
    assert all(p.dtype == torch.float32 for p in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_precision_final_batch():
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("BF16 required")
    model = ResearchNet(ExperimentConfig(input_dim=8, hidden_dims=[16], sparsity=0.3)).cuda().eval()
    result = measure_precision(
        model, torch.randn(13, 8), torch.arange(13) % 10, 4, Namespace(warmup=2, samples=3, blocks=2)
    )
    assert result["quality"]["examples"] == 13
    assert result["timings"]["bf16"]["matched_reference"] == "fp32"
    summary = reduce_precision([{"seed": 0, **result}], 2, 0.2)
    assert summary["delta_sd_pp"] is None
    assert not summary["latency_screen"]


def test_independent_latency_and_accuracy_decisions():
    pair = {"wins_over_noise": 4, "p95_ratio": 1.04}
    row = {
        "quality": {"delta_pp": -0.3, "changed_predictions": 8, "examples": 1000},
        "timings": {
            "fp32": {"wall": {"median_us": 200}},
            "bf16": {"wall": {"median_us": 120}, "vs_matched": pair},
        },
    }
    cases = [{"seed": seed, **row} for seed in range(3)]
    summary = reduce_precision(cases, 5, 0.2)
    assert summary["latency_screen"] and not summary["within_mean_margin"]
    assert summary["changed_predictions"] == 24
    pair["p95_ratio"] = 1.1
    assert not reduce_precision(cases, 5, 0.4)["latency_screen"]
