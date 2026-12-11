import json

import pytest

from sparsity_lab.compare import PROTOCOL
from sparsity_lab.records import case_id, digest, manifest, save_json
from sparsity_lab.training_report import compare_training, source_fingerprint


def arm(tmp_path, name, seed, seconds, kernel=False, weights=False):
    path = tmp_path / f"{name}-{seed}.json"
    meta = {
        **dict.fromkeys(PROTOCOL, "shared"),
        "datasets": ["mnist"],
        "seed_ids": [seed],
        "sparsity": [0.3],
        "hidden_dims": [10],
        "input_features": 784,
        "cpu_latency": False,
        "checkpoints": weights,
        "epochs": 1,
        "device": "cuda",
        "train_triton": kernel,
        "triton": "3.8" if kernel else None,
        "source_sha256": source_fingerprint(kernel),
    }
    row = {
        "dataset": "mnist",
        "seed": seed,
        "sparsity": 0.3,
        "final_acc": 0.95,
        "curve": [0.95],
        "layer_active": [0.2],
        "dense_macs": 7940,
        "effective_macs": 7860,
        "train_eval_seconds": seconds,
        "peak_allocated_bytes": 1000,
    }
    if weights:
        checkpoint = path.parent / (path.name + ".weights") / (case_id("mnist", 0.3, seed) + ".pt")
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"sample")
        row["weights_sha256"] = digest(checkpoint)
    save_json(path, manifest(meta, [row]))
    return path


def test_timing_pairing(tmp_path):
    original = [arm(tmp_path, "base", s, v) for s, v in enumerate((10, 14, 16))]
    candidate = [arm(tmp_path, "alt", s, v, kernel=True) for s, v in enumerate((10, 2, 8))]
    result = compare_training(original, list(reversed(candidate)))["groups"][0]
    assert [p["speedup"] for p in result["pairs"]] == [1, 7, 2]
    assert result["median_paired_speedup"] == 2
    assert result["pairs"][0]["same_checkpoint_bytes"] is None
    with pytest.raises(ValueError, match="identical"):
        compare_training(original, candidate[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        compare_training(original * 2, candidate)
    with pytest.raises(ValueError, match="Inconsistent"):
        compare_training([original[0], candidate[1]], candidate)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("batch_size", 64, "identical"),
        ("source_sha256", "edited", "source"),
        ("triton", "other", "Triton"),
        ("train_eval_seconds", 0, "elapsed"),
        ("peak_allocated_bytes", None, "memory"),
    ],
)
def test_reject_invalid_timing(tmp_path, field, value, reason):
    a, b = arm(tmp_path, "a", 0, 2), arm(tmp_path, "b", 0, 1)
    raw = json.loads(b.read_text())
    target = raw["meta"] if field in raw["meta"] else raw["runs"][0]
    target[field] = value
    save_json(b, raw)
    with pytest.raises(ValueError, match=reason):
        compare_training([a], [b])


def test_training_weights(tmp_path):
    a, b = arm(tmp_path, "a", 0, 2, weights=True), arm(tmp_path, "b", 0, 1, kernel=True, weights=True)
    assert compare_training([a], [b])["groups"][0]["pairs"][0]["same_checkpoint_bytes"]
    next(tmp_path.rglob("*.pt")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed weights"):
        compare_training([a], [b])


def test_source_and_seed_mismatch(tmp_path):
    a = arm(tmp_path, "base", 0, 2)
    b = arm(tmp_path, "alt", 0, 1, kernel=True)
    raw = json.loads(b.read_text())
    raw["meta"]["source_sha256"] = "wrong"
    save_json(b, raw)
    with pytest.raises(ValueError, match="source revision"):
        compare_training([a], [b])
    with pytest.raises(ValueError, match="identical"):
        compare_training([a], [arm(tmp_path, "alt", 1, 1)])


def test_grouping_and_same_basename(tmp_path):
    files = []
    for seed in (0, 1):
        path = arm(tmp_path, "base", seed, 2)
        dest = tmp_path / str(seed) / "study.json"
        dest.parent.mkdir()
        files.append(path.rename(dest))
    result = compare_training(files, files)
    assert len(result["baseline_files"]) == 2
    merged = tmp_path / "merged.json"
    meta = json.loads(files[0].read_text())["meta"]
    meta["seed_ids"] = [0, 1]
    save_json(merged, manifest(meta, [json.loads(p.read_text())["runs"][0] for p in files]))
    with pytest.raises(ValueError, match="grouping"):
        compare_training(files, [merged])
