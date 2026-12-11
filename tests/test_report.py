from copy import deepcopy

import pytest

from sparsity_lab.records import digest, save_json
from sparsity_lab.report import aggregate, paired_evidence


@pytest.fixture
def pair(tmp_path):
    study = tmp_path / "study.json"
    paths = []
    seeds = [0, 1, 2]
    save_json(
        study,
        {
            "complete": True,
            "meta": {"seed_ids": seeds},
            "runs": [
                {"dataset": "mnist", "seed": s, "sparsity": 0.3, "weights_sha256": str(s)} for s in seeds
            ],
        },
    )
    for seed in seeds:
        path = tmp_path / f"bench-{seed}.json"
        wall = {
            "median_us": 100 + seed,
            "p95_us": 110 + seed,
            "images_per_second": 9000,
            "block_medians_us": [100] * 5,
        }
        check = {"passed": True, "examples": 100, "agreement": 1.0, "max_abs_error": 0}
        case = {
            "backend": "cpu",
            "batch": 1,
            "sparsity": 0.3,
            "raw_pixel_active": 0.2,
            "weights_sha256": str(seed),
            "reference": "dense",
            "excluded": [],
            "timings": {"dense": {"wall": wall}},
            "checks": {"dense": check},
        }
        if seed != 1:
            case["timings"]["other"] = {"wall": deepcopy(wall)}
            case["checks"]["other"] = check
        else:
            case["excluded"] = ["other"]
        meta = {
            "study_sha256": digest(study),
            "seed": seed,
            "backend": ["cpu"],
            "dataset": "mnist",
            "sparsity": [0.3],
            "blocks": 5,
        }
        save_json(path, {"complete": True, "meta": meta, "cases": [case]})
        paths.append(path)
    return paths, study


def test_reduce_all_seeds(pair):
    paths, study = pair
    result = aggregate(paths[::-1], study)
    assert result["meta"]["seed_ids"] == [0, 1, 2]
    row = result["cases"][0]
    assert row["excluded"] == ["other"]
    assert set(row["timings"]) == {"dense"}
    assert row["timings"]["dense"]["wall"]["median_us"] == 101
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate([*paths, paths[0]], study)
    with pytest.raises(ValueError, match="each study seed"):
        aggregate(paths[1:], study)


@pytest.mark.parametrize("problem", ["hash", "weight", "protocol", "partial", "duplicate", "parity", "ref"])
def test_bad_inputs(pair, problem):
    import json

    paths, study = pair
    doc = json.loads(paths[0].read_text())
    if problem == "hash":
        doc["meta"]["study_sha256"] = "wrong"
    if problem == "weight":
        doc["cases"][0]["weights_sha256"] = "wrong"
    if problem == "protocol":
        doc["meta"]["blocks"] = 4
    if problem == "partial":
        doc["complete"] = False
    if problem == "duplicate":
        doc["cases"].append(doc["cases"][0])
    if problem == "parity":
        doc["cases"][0]["checks"]["dense"]["passed"] = False
    if problem == "ref":
        doc["cases"][0]["reference"] = "mismatched"
    save_json(paths[0], doc)
    with pytest.raises(ValueError):
        aggregate(paths, study)


def test_latency_gate():
    fast = {"comparison": {"median_paired_gain_pct": 7, "wins_over_noise": 4, "p95_ratio": 1.04}}
    rows = [deepcopy(fast) for _ in range(3)]
    assert paired_evidence(rows, "comparison", 5)["passes_latency_gate"]
    assert not paired_evidence(rows[1:], "comparison", 5)["passes_latency_gate"]
    rows[2]["comparison"]["p95_ratio"] = 1.06
    assert not paired_evidence(rows, "comparison", 5)["passes_latency_gate"]
