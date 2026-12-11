from argparse import Namespace

import numpy as np
import pytest
import torch

from sparsity_lab.benchmark import (
    block_order,
    comparison,
    cpu_benchmark,
    cuda_benchmark,
    distribution,
    parity,
)
from sparsity_lab.experiment import ExperimentConfig, ResearchNet, TopKSparse
from sparsity_lab.inference import (
    LegacyThreshold,
    dense_forward,
    folded_tensors,
    indexed_forward,
    input_skip,
    select,
)
from sparsity_lab.study import fold, numpy_inference

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SMOKE = Namespace(warmup=2, blocks=2, samples=3, graphs=True, triton=False, native=False, direct=False)


def test_guard_requires_direct_cuda(tmp_path):
    from sparsity_lab.benchmark import parser, run

    for opts in [["--backend", "cpu", "--direct"], ["--backend", "cuda"]]:
        args = parser().parse_args(
            ["--study", str(tmp_path / "study.json"), "--out", str(tmp_path / "out.json"), "--guarded", *opts]
        )
        with pytest.raises(ValueError, match="--guarded requires"):
            run(args)


def test_units_and_paired_comparison():
    assert block_order([], 1) == []
    ref = distribution([[100, 100], [100, 100]], 32)
    assert ref["images_per_second"] == 320000
    fast = distribution([[50, 50], [80, 80]], 32)
    # The second block's 20% gain is below the candidate's 23% relative MAD.
    assert comparison(ref, fast)["wins_over_noise"] == 1
    assert comparison(ref, fast)["median_paired_gain_pct"] == pytest.approx(35)
    with pytest.raises(ValueError):
        distribution([[0]], 1)
    with pytest.raises(ValueError, match="Block"):
        comparison(ref, distribution([[1]], 1))
    assert len({block_order(["a", "b", "c"], i)[1] for i in range(6)}) == 3
    names = list(range(10))
    assert all(set(block_order(names, i)[j] for i in names) == set(names) for j in names)
    assert not parity([[1, 1]], [[1, 1.000001]])["passed"]
    with pytest.raises(FloatingPointError):
        parity([[1]], [[float("nan")]])


@pytest.mark.parametrize("device", DEVICES)
def test_ties(device):
    h = torch.tensor([[3.0, 3, 3, 2], [1, 0, -1, 0]], device=device)
    for method in ["sort", "threshold"]:
        torch.testing.assert_close(select(h, 2, method), TopKSparse(0.5)(h))
    assert select(h, 2, "legacy")[0].count_nonzero() == 3
    assert torch.equal(select(h, 2, "legacy"), LegacyThreshold(0.5)(h))
    distinct = torch.arange(100, device=device).reshape(1, -1).float()
    assert LegacyThreshold(0.29)(distinct).count_nonzero() == 28
    assert TopKSparse(0.29)(distinct).count_nonzero() == 29


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("f", [1.0, 0.1, 0.5])
@torch.inference_mode()
def test_variants(device, f):
    torch.manual_seed(19)
    cfg = ExperimentConfig(input_dim=8, hidden_dims=[12, 8], sparsity=f)
    model = ResearchNet(cfg).to(device).eval()
    x = torch.randn(12, 8, device=device)
    layers = folded_tensors(model)
    for fn in (dense_forward(layers, f), indexed_forward(layers, f)):
        torch.testing.assert_close(fn(x), model(x), rtol=1e-4, atol=1e-5)
    cpu_layers = fold(model)
    dense = numpy_inference(cpu_layers, f, False)
    skip = input_skip(cpu_layers, f, -0.5)
    for sample in (np.full(8, -0.5, np.float32), np.arange(8, dtype=np.float32)):
        np.testing.assert_allclose(skip(sample), dense(sample), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_benchmark_smoke(device):
    torch.manual_seed(14)
    model = ResearchNet(ExperimentConfig(input_dim=8, hidden_dims=[16], sparsity=0.25)).to(device).eval()
    x = torch.randn(8, 8)
    if device == "cuda":
        report = cuda_benchmark(model, x, 4, SMOKE)
        assert "model_graph" in report["timings"]
        for name in ["folded_graph", "indexed_graph", "legacy_model_graph"]:
            assert report["checks"][name]["passed"]
            if name != "legacy_model_graph":
                assert report["timings"][name]["matched_reference"] == "model_graph"
            assert "vs_own_eager" in report["timings"][name]
        assert report["timings"]["model"]["device"]["median_us"] > 0
    else:
        report = cpu_benchmark(model, x, "mnist", SMOKE)
    assert report["checks"][report["reference"]]["passed"]
    assert len(report["timings"][report["reference"]]["wall"]["block_medians_us"]) == 2


@torch.inference_mode()
def test_failed_fold_preserves_batch_one_reference(monkeypatch):
    from sparsity_lab import benchmark

    model = ResearchNet(ExperimentConfig(input_dim=8, hidden_dims=[16], sparsity=0.2)).eval()
    layers = fold(model)
    layers[-1][1][:] += 1.0
    monkeypatch.setattr(benchmark, "fold", lambda model: layers)
    result = cpu_benchmark(model, torch.randn(6, 8), "mnist", SMOKE)
    assert not result["checks"]["dense"]["passed"]
    assert list(result["timings"]) == ["torch_model"]
