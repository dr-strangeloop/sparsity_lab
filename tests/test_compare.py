import json

import pytest

from sparsity_lab.compare import PROTOCOL, compare
from sparsity_lab.records import manifest, save_json


def write(tmp_path, features, accuracy):
    doc = {
        "schema_version": 3,
        "complete": True,
        "missing": [],
        "meta": {
            **dict.fromkeys(PROTOCOL, "same"),
            "datasets": ["mnist", "fashion"],
            "checkpoints": False,
            "cpu_latency": False,
            "validation_size": 5000,
            "split_seed": 2026,
            "seed_ids": [0, 1],
            "epochs": 1,
            "sparsity": [1.0],
            "input_features": features,
            "hidden_dims": [16],
            "evaluation": "validation",
            "dataset_sha256": {"mnist": "mnist-digest", "fashion": "fashion-digest"},
        },
        "runs": [
            {
                "dataset": ds,
                "sparsity": 1.0,
                "seed": seed,
                "final_acc": value,
                "curve": [value],
                "layer_active": [0.5],
                "columns": list(range(features)) if features != 784 else None,
                "dense_macs": features * 16 + 160,
                "effective_macs": features * 16 + 80,
            }
            for ds, values in accuracy.items()
            for seed, value in enumerate(values)
        ],
    }
    path = tmp_path / f"{features}.json"
    save_json(path, manifest(doc["meta"], doc["runs"]))
    return path


def test_margin_and_control(tmp_path):
    base = write(tmp_path, 784, {"mnist": [0.98, 0.99], "fashion": [0.89, 0.90]})
    alt = write(tmp_path, 512, {"mnist": [0.98, 0.99], "fashion": [0.888, 0.898]})
    result = compare(base, [alt])
    row = result["settings"][1]
    assert row["within_mean_margin"]
    assert row["datasets"]["fashion"]["delta_pp"] == pytest.approx(-0.2)
    assert row["datasets"]["fashion"]["modeled_ratio_to_control"] < 1
    assert not compare(base, [alt], 0.1)["settings"][1]["within_mean_margin"]
    with pytest.raises(ValueError, match="Margin"):
        compare(base, [], float("nan"))
    with pytest.raises(ValueError, match="Duplicate"):
        compare(base, [base])


def test_validation_studies_cannot_enter_test_timing(tmp_path):
    from sparsity_lab.predict_check import measure

    base = write(tmp_path, 784, {"mnist": [0.98, 0.99], "fashion": [0.89, 0.90]})
    with pytest.raises(ValueError, match="final test"):
        measure(base, [], tmp_path)


def test_reject_unmatched_data(tmp_path):
    base = write(tmp_path, 784, {"mnist": [0.98, 0.99], "fashion": [0.89, 0.90]})
    alt = write(tmp_path, 512, {"mnist": [0.98, 0.99], "fashion": [0.88, 0.89]})
    raw = json.loads(alt.read_text())
    raw["meta"]["evaluation"] = "test"
    save_json(alt, raw)
    with pytest.raises(ValueError, match="evaluation"):
        compare(base, [alt])
    raw["runs"].pop()
    save_json(alt, raw)
    with pytest.raises(ValueError, match="Missing"):
        compare(base, [alt])


def test_missing_protocol_and_inconsistent_summary(tmp_path):
    base = write(tmp_path, 784, {"mnist": [0.98, 0.99], "fashion": [0.89, 0.90]})
    raw = json.loads(base.read_text())
    precision = raw["meta"].pop("precision")
    save_json(base, raw)
    with pytest.raises(ValueError, match="precision"):
        compare(base, [])
    raw["meta"]["precision"] = precision
    raw["summary"] = {}
    save_json(base, raw)
    with pytest.raises(ValueError, match="summary"):
        compare(base, [])


def test_seed_order_and_future_options(tmp_path):
    base = write(tmp_path, 784, {"mnist": [0.98, 0.99], "fashion": [0.89, 0.90]})
    alt = write(tmp_path, 512, {"mnist": [0.99, 0.98], "fashion": [0.88, 0.89]})
    raw = json.loads(alt.read_text())
    raw["meta"]["seed_ids"].reverse()
    raw["meta"]["datasets"].reverse()
    save_json(alt, raw)
    result = compare(base, [alt])
    assert result["settings"][1]["datasets"]["mnist"]["paired_deltas_pp"] == pytest.approx([1, -1])
    assert result["column_sha256"][alt.name]["mnist"] == raw["column_sha256"]["mnist"]
    raw["meta"]["new_training_setting"] = None
    save_json(alt, raw)
    with pytest.raises(ValueError, match="new_training_setting"):
        compare(base, [alt])
