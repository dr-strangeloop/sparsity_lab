import json

import pytest
import torch

from sparsity_lab import study
from sparsity_lab.records import atomic_write, manifest, resume_runs, run_lock, save_json, summarize


def options(tmp_path, *flags):
    return study.parser().parse_args(
        [
            "--out",
            str(tmp_path / "nested/results.json"),
            "--device",
            "cpu",
            "--offline",
            "--epochs",
            "1",
            "--seeds",
            "1",
            "--datasets",
            "mnist",
            "--sparsity",
            "1",
            "0.3",
            "--hidden-dims",
            "8",
            "4",
            "--batch-size",
            "4",
            "--no-cpu-latency",
            *flags,
        ]
    )


def tiny_data(*args):
    rng = torch.Generator().manual_seed(77)
    return (
        torch.randn(12, 784, generator=rng),
        torch.arange(12) % 10,
        torch.randn(5, 784, generator=rng),
        torch.arange(5),
    )


def test_interrupt_resume_and_checkpoint(tmp_path, monkeypatch):
    args = options(tmp_path, "--checkpoints")
    monkeypatch.setattr(study, "load", tiny_data)
    monkeypatch.setattr(study, "dataset_hashes", lambda args: {"mnist": "synthetic"})
    original = study.train_one

    def interrupt(name, data, cfg, device, **kwargs):
        if cfg.sparsity < 1:
            raise KeyboardInterrupt
        return original(name, data, cfg, device, **kwargs)

    monkeypatch.setattr(study, "train_one", interrupt)
    with pytest.raises(KeyboardInterrupt):
        study.run(args)
    partial = json.loads(args.out.read_text())
    assert not partial["complete"] and partial["missing"] == ["mnist-k0.3-s0"]
    with pytest.raises(FileExistsError):
        study.run(args)
    args.resume = True
    monkeypatch.setattr(study, "train_one", original)
    result = study.run(args)
    assert result["complete"] and result["runs"][0] == partial["runs"][0]
    assert len(result["runs"]) == 2
    monkeypatch.setattr(study, "load", lambda *a: pytest.fail("resume reloaded data"))
    assert study.run(args) == result
    args.lr *= 2
    with pytest.raises(ValueError, match="configuration"):
        study.run(args)
    args.lr /= 2
    next(tmp_path.rglob("*.pt")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="weights"):
        study.run(args)


def test_atomic_output_and_lock(tmp_path):
    path = tmp_path / "out.json"
    with run_lock(path):
        with pytest.raises(ValueError, match="owns"), run_lock(path):
            pass
    save_json(path, {"original": True})

    def interrupted(f):
        f.write(b"[")
        raise OSError("interrupted")

    with pytest.raises(OSError):
        atomic_write(path, interrupted)
    with pytest.raises(ValueError):
        save_json(path, {"bad": float("nan")})
    assert json.loads(path.read_text()) == {"original": True}


@pytest.mark.parametrize(
    "flags",
    [
        ["--sparsity", "0"],
        ["--sparsity", "0.2", "0.2"],
        ["--seeds", "0"],
        ["--datasets", "mnist", "mnist"],
        ["--validation-size", "59999"],
        ["--epochs", "0"],
        ["--batch-size", "59999"],
        ["--out", "invalid.txt"],
    ],
)
def test_bad_options(tmp_path, flags):
    with pytest.raises(ValueError):
        study.configuration(options(tmp_path, *flags))


def test_paired_summary(tmp_path):
    def row(seed, fraction, accuracy, latency):
        return dict(
            dataset="mnist",
            seed=seed,
            sparsity=fraction,
            final_acc=accuracy,
            curve=[accuracy],
            layer_active=[0.1, 0.1],
            effective_macs=3,
            dense_macs=4,
            latency_us={"dense": latency, "sparse_aware": latency + 10},
        )

    runs = [row(0, 1.0, 0.9, 20), row(1, 1.0, 0.8, 30), row(1, 0.3, 0.79, 35)]
    summary = summarize(runs)["mnist"]
    assert summary["1.0"]["latency_us"]["dense"] == 25
    assert summary["0.3"]["delta_pp"] == pytest.approx(-1)
    assert summary["0.3"]["acc_std"] is None
    assert summary["0.3"]["paired_seeds"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(runs + runs)
    args = options(tmp_path, "--seeds", "2", "--cpu-latency")
    meta = study.configuration(args)
    doc = manifest(meta, runs)
    doc["complete"] = True
    save_json(args.out, doc)
    with pytest.raises(ValueError, match="Inconsistent"):
        resume_runs(args.out, meta, True)
    doc["runs"][0].pop("curve")
    save_json(args.out, doc)
    with pytest.raises(ValueError, match="Invalid completed"):
        resume_runs(args.out, meta, True)


def test_holdout_never_reads_test(monkeypatch):
    class Data:
        def __len__(self):
            return len(self.targets)

        def __init__(self, root, train, download):
            assert train and not download
            self.data = torch.arange(30).reshape(10, 3)
            self.targets = torch.arange(10)

    monkeypatch.setitem(study.DATASETS, "toy", (Data, 0, 1))
    a = study.load("toy", "cpu", validation_size=3, download=False)
    b = study.load("toy", "cpu", validation_size=3, download=False)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    assert set(a[1].tolist()).isdisjoint(a[3].tolist())
    assert len(a[1]) == 7 and len(a[3]) == 3
