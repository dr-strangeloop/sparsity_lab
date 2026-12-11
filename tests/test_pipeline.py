import json
import sys
from importlib.util import find_spec

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from sparsity_lab import benchmark, experiment, study
from sparsity_lab.explorer import benchmark_rows, read_document


class TinyDigits:
    def __init__(self, root, train, download, transform=None):
        self.transform = transform
        g = torch.Generator().manual_seed(int(train))
        n = 24 if train else 7
        self.data = torch.randint(0, 256, (n, 28, 28), generator=g, dtype=torch.uint8)
        self.targets = torch.arange(n) % 10

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        x = self.data[i]
        return (self.transform(x.numpy()) if self.transform else x.float() / 255), self.targets[i]


def test_legacy_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment.datasets, "MNIST", TinyDigits)
    out = tmp_path / "legacy.json"
    monkeypatch.setattr(
        sys, "argv", ["experiment.py", "--sparsity", "0", "0.29", "--epochs", "1", "--out", str(out)]
    )
    experiment.main()
    kind, doc = read_document(out.read_bytes())
    assert kind == "legacy" and set(doc) == {"standard", "sparse_29pct"}
    assert doc["standard"][0]["energy_uj"] > doc["sparse_29pct"][0]["energy_uj"] > 0
    with pytest.raises(FileExistsError):
        experiment.main()
    for levels in ([], [1, 0], [0.125], [-0.1]):
        with pytest.raises(ValueError):
            experiment.run_full_study(levels, 1, out)


@pytest.mark.parametrize("fraction", [1.0, 0.3])
def test_legacy_uneven_evaluation(fraction):
    torch.manual_seed(12)
    cfg = experiment.ExperimentConfig(input_dim=4, hidden_dims=[8, 4], sparsity=fraction)
    model = experiment.ResearchNet(cfg).eval()
    data = torch.randn(13, 4)
    labels = torch.arange(13) % 10
    criterion = torch.nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(data, labels), batch_size=6)
    loss, acc, active = experiment.evaluate(model, loader, criterion, "cpu")
    assert loss == pytest.approx(criterion(model(data), labels).item())
    assert acc == pytest.approx((model(data).argmax(1) == labels).float().mean().item())
    assert active == pytest.approx(model.count_active_neurons(data))
    with pytest.raises(ValueError, match="Empty"):
        experiment.evaluate(model, [], criterion, "cpu")


@pytest.mark.parametrize("features", [784, 32])
def test_study_to_benchmark(tmp_path, monkeypatch, features):
    monkeypatch.setitem(study.DATASETS, "mnist", (TinyDigits, 0.1307, 0.3081))
    path = tmp_path / "study.json"
    report = tmp_path / "bench.json"
    study_args = [
        "--device",
        "cpu",
        "--datasets",
        "mnist",
        "--epochs",
        "2",
        "--seeds",
        "1",
        "--sparsity",
        "1",
        "0.3",
        "--input-features",
        str(features),
        "--batch-size",
        "6",
        "--hidden-dims",
        "12",
        "8",
        "--offline",
        "--checkpoints",
        "--out",
        str(path),
    ]
    study.main(study_args)
    study.main([*study_args, "--resume"])
    with pytest.raises(SystemExit):
        study.main([*study_args, "--resume", "--input-features", "14"])
    doc = json.loads(path.read_text())
    assert doc["complete"] and doc["runs"][0]["evaluation_samples"] == 7
    assert bool(doc["column_sha256"]) == (features != 784)
    if find_spec("sparsity_lab_native") is not None:
        from sparsity_lab.explorer import prediction_rows
        from sparsity_lab.native import load_predictor
        from sparsity_lab.predict_check import measure

        images = TinyDigits(tmp_path, train=False, download=False).data
        for row in doc["runs"]:
            predict = load_predictor(path, dataset="mnist", keep=row["sparsity"])
            model = benchmark.restore(path, row, "cpu")
            inputs = ((images.float() / 255 - 0.1307) / 0.3081).flatten(1)
            if model.columns is not None:
                inputs = inputs[:, model.columns]
            with torch.no_grad():
                expected = torch.cat([model(x[None]) for x in inputs]).numpy()
            assert benchmark.parity(expected, [predict(image.numpy()) for image in images])["passed"]
        initial_threads = torch.get_num_threads()
        comparison = measure(path, [], tmp_path, blocks=7, warmup=1, compare_lookup=features == 32)
        assert comparison["raw_cpu"]["threads"] == 1 and torch.get_num_threads() == initial_threads
        kind, checked = read_document(json.dumps(comparison))
        assert kind == "comparison"
        rows = prediction_rows(checked, "mnist")
        assert len(rows) == 2
        assert all(r["Predictions"] == 7 and r["p95 (µs)"] >= r["Median (µs)"] > 0 for r in rows)
        with pytest.raises(ValueError, match="divide"):
            measure(path, [], tmp_path, blocks=2)
        with pytest.raises(ValueError, match="Duplicate"):
            measure(path, [path], tmp_path)
        assert torch.get_num_threads() == initial_threads
        with monkeypatch.context() as m:
            m.setattr("sparsity_lab.predict_check.dataset_hashes", lambda args: {})
            with pytest.raises(ValueError, match="fingerprint"):
                measure(path, [], tmp_path)
        for change in ({"threads": 0}, {"blocks": 3}, {"arch": None}):
            with pytest.raises(ValueError):
                read_document(json.dumps({**checked, "raw_cpu": {**checked["raw_cpu"], **change}}))
        observation = checked["settings"][0]["datasets"]["mnist"]["raw_cpu"][0]
        if features == 32:
            assert observation["identical_logits"] and "vs_indexed_lookup" in observation
            assert observation["indexed_lookup"]["timed_fallbacks"] == observation["timed_fallbacks"]
        else:
            assert "indexed_lookup" not in observation
        for item in (
            {"seed": 9},
            {"correct": 8},
            {"timed_fallbacks": -1},
            {"wall": {}},
            {"wall": {**observation["wall"], "block_p95_us": []}},
            {"check": {**observation["check"], "passed": False}},
        ):
            original = observation.copy()
            observation.update(item)
            with pytest.raises(ValueError):
                read_document(json.dumps(checked))
            observation.update(original)
    args = benchmark.parser().parse_args(
        [
            "--study",
            str(path),
            "--out",
            str(report),
            "--backend",
            "cpu",
            "--images",
            "7",
            "--warmup",
            "1",
            "--samples",
            "2",
            "--blocks",
            "2",
        ]
    )
    data = benchmark.run(args)
    assert data["complete"] and len(data["cases"]) == 2
    assert read_document(report.read_bytes())[0] == "benchmark"
    assert len(benchmark_rows(data, "cpu", 1)) >= 2
    with pytest.raises(FileExistsError):
        benchmark.run(args)
    args.out = tmp_path / "second.json"
    args.seed = 42
    with pytest.raises(ValueError, match="Missing requested"):
        benchmark.run(args)
    args.seed = 0
    doc["meta"]["dataset_sha256"]["mnist"] = "changed"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="fingerprint"):
        benchmark.run(args)
    doc["runs"][0]["weights_sha256"] = "changed"
    with pytest.raises(ValueError, match="checksum"):
        benchmark.restore(path, doc["runs"][0], "cpu")
