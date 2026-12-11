"""Format observed results without importing PyTorch or starting a training job."""

import csv
import io
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

from sparsity_lab.records import summarize

ROOT = Path(__file__).resolve().parent
if (ROOT / "examples").is_dir():
    ROOT = ROOT / "examples"
elif not (ROOT / "results").is_dir():
    ROOT = ROOT.parent

DATASET_LABELS = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}


def label(fraction):
    return "ReLU" if float(fraction) == 1 else f"Top {float(fraction) * 100:g}%"


def _invalid_number(value):
    raise ValueError(f"Nonfinite number {value}")


def _validate_raw_cpu(score, seeds, blocks):
    observations = score["raw_cpu"]
    if [r["seed"] for r in observations] != seeds:
        raise ValueError("Inconsistent raw CPU seeds")
    for item in observations:
        check, wall = item["check"], item["wall"]
        n = check["examples"]
        if (
            type(n) is not int
            or n <= 0
            or n % blocks
            or check["passed"] is not True
            or check["agreement"] != 1
            or check["prediction_mismatches"] != 0
            or check["max_abs_error"] < 0
            or not 0 <= item["study_accuracy"] <= 1
            or any(type(item[k]) is not int or not 0 <= item[k] <= n for k in ("correct", "timed_fallbacks"))
            or abs(item["correct"] - n * item["study_accuracy"]) > 1 + 1e-8
            or not 0 < wall["median_us"] <= wall["p95_us"]
            or any(
                len(wall[k]) != blocks or not all(x > 0 for x in wall[k])
                for k in ("block_medians_us", "block_p95_us")
            )
        ):
            raise ValueError("Invalid raw CPU measurement")
    if not math.isclose(
        100 * mean(r["study_accuracy"] for r in observations), score["accuracy_pct"], abs_tol=1e-8
    ):
        raise ValueError("Inconsistent raw CPU study accuracy")
    return observations[0]["check"]["examples"]


def validate_comparison(doc):
    protocol = doc["protocol"]
    datasets, seeds = protocol["datasets"], protocol["seed_ids"]
    if (
        not isinstance(datasets, list)
        or not datasets
        or not set(datasets) <= DATASET_LABELS.keys()
        or len(set(datasets)) != len(datasets)
        or not isinstance(seeds, list)
        or not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int for seed in seeds)
        or protocol["evaluation"] not in ("validation", "test")
        or type(doc["margin_pp"]) not in (int, float)
        or not 0 <= doc["margin_pp"] <= 100
    ):
        raise ValueError("Invalid comparison protocol")
    seen, baseline = set(), []
    raw_counts = {}
    if "raw_cpu" in doc:
        raw = doc["raw_cpu"]
        if (
            protocol["evaluation"] != "test"
            or raw["method"] != "load_predictor"
            or not isinstance(raw["arch"], str)
            or type(raw["threads"]) is not int
            or raw["threads"] != 1
            or type(raw["blocks"]) is not int
            or raw["blocks"] <= 0
        ):
            raise ValueError("Invalid raw CPU protocol")
    for row in doc["settings"]:
        dims = row["hidden_dims"]
        if (
            not isinstance(dims, list)
            or not dims
            or any(type(w) is not int or w < 1 for w in dims)
            or type(row["features"]) is not int
            or not 1 <= row["features"] <= 784
            or type(row["keep"]) not in (float, int)
            or not 0 < row["keep"] <= 1
            or set(row["datasets"]) != set(datasets)
            or not isinstance(row["study"], str)
        ):
            raise ValueError("Invalid architecture")
        key = (row["features"], tuple(dims), row["keep"])
        if key in seen:
            raise ValueError("Duplicate architecture")
        seen.add(key)
        if row["study"] == doc["baseline"] and row["keep"] == 1:
            baseline.append(row)
        for ds, score in row["datasets"].items():
            if "raw_cpu" in doc:
                n = _validate_raw_cpu(score, seeds, raw["blocks"])
                if raw_counts.setdefault(ds, n) != n or any(
                    r["check"]["examples"] != n for r in score["raw_cpu"]
                ):
                    raise ValueError("Mismatched raw CPU test splits")
            changes = score["paired_deltas_pp"]
            if (
                not isinstance(changes, list)
                or len(changes) != len(seeds)
                or not all(type(x) in (int, float) and -100 <= x <= 100 for x in changes)
                or not 0 <= score["accuracy_pct"] <= 100
                or not 0 < score["modeled_macs"] <= score["dense_macs"]
                or not math.isclose(mean(changes), score["delta_pp"], abs_tol=1e-8)
            ):
                raise ValueError("Invalid paired metrics")
    if len(baseline) != 1:
        raise ValueError("Missing or ambiguous ReLU control")
    if any(any(score["paired_deltas_pp"]) for score in baseline[0]["datasets"].values()):
        raise ValueError("Invalid ReLU control deltas")
    for row in doc["settings"]:
        for ds, score in row["datasets"].items():
            ref = baseline[0]["datasets"][ds]["accuracy_pct"]
            if not math.isclose(score["accuracy_pct"] - ref, score["delta_pp"], abs_tol=1e-8):
                raise ValueError("Inconsistent accuracy delta")
    return baseline[0]


def comparison_rows(doc, dataset, margin, same_shape=False):
    """Subtract paired deltas seed by seed to switch to each architecture's own ReLU."""
    base = validate_comparison(doc)

    def shape(row):
        return row["features"], tuple(row["hidden_dims"])

    controls = {shape(row): row for row in doc["settings"] if row["keep"] == 1}
    rows = []
    for row in doc["settings"]:
        control = controls.get(shape(row)) if same_shape else base
        if control is None:
            raise ValueError("Each architecture needs a ReLU control for this comparison")
        deltas = {
            ds: [
                a - b
                for a, b in zip(
                    score["paired_deltas_pp"], control["datasets"][ds]["paired_deltas_pp"], strict=True
                )
            ]
            for ds, score in row["datasets"].items()
        }
        score = row["datasets"][dataset]
        paired = deltas[dataset]
        rows.append(
            {
                "Pixels": row["features"],
                "Hidden widths": " × ".join(map(str, row["hidden_dims"])),
                "Activation": label(row["keep"]),
                "Accuracy (%)": score["accuracy_pct"],
                "Paired Δ (pp)": mean(paired),
                "Paired SD (pp)": stdev(paired) if len(paired) > 1 else None,
                "Modeled MACs": score["modeled_macs"],
                "Mean within margin on all datasets": all(
                    mean(vals) >= -margin - 1e-10 for vals in deltas.values()
                ),
            }
        )
    return sorted(rows, key=lambda r: r["Modeled MACs"])


def prediction_rows(doc, dataset):
    """One point per model, using accuracy observed through the raw-image API."""
    validate_comparison(doc)
    rows = []
    for setting in doc["settings"]:
        records = setting["datasets"][dataset]["raw_cpu"]
        n = records[0]["check"]["examples"]
        accuracy = [100 * r["correct"] / n for r in records]
        rows.append(
            {
                "Pixels": setting["features"],
                "Hidden widths": " × ".join(map(str, setting["hidden_dims"])),
                "Activation": label(setting["keep"]),
                "API accuracy (%)": mean(accuracy),
                "Seed SD (pp)": stdev(accuracy) if len(accuracy) > 1 else None,
                "Median (µs)": median(r["wall"]["median_us"] for r in records),
                "p95 (µs)": median(r["wall"]["p95_us"] for r in records),
                "Fallback (%)": 100 * mean(r["timed_fallbacks"] for r in records) / n,
                "Predictions": len(records) * n,
            }
        )
    # Preserve setting order so the same model keeps its chart color across datasets.
    return rows


def read_document(raw):
    """Reject malformed uploads. Recompute study aggregates from the per-seed evidence."""
    try:
        doc = json.loads(raw, parse_constant=_invalid_number)
        json.dumps(doc, allow_nan=False)
        if not isinstance(doc, dict):
            raise ValueError("Expected a JSON object")
        if "settings" in doc and "protocol" in doc:
            validate_comparison(doc)
            return "comparison", doc
        if "standard" in doc:
            for key, rows in doc.items():
                if key != "standard" and not (
                    key.startswith("sparse_") and key.endswith("pct") and key[7:-3].isdigit()
                ):
                    raise ValueError("Unknown legacy setting")
                if not rows or any(
                    not 0 <= r["val_acc"] <= 1 or not isinstance(r["epoch"], int) for r in rows
                ):
                    raise ValueError("Invalid legacy curve")
                if [r["epoch"] for r in rows] != list(range(1, len(rows) + 1)):
                    raise ValueError("Expected consecutive legacy epochs")
            return "legacy", doc
        meta = doc["meta"]
        if type(doc.get("complete", True)) is not bool or not isinstance(doc.get("missing", []), list):
            raise ValueError("Invalid coverage metadata")
        if "cases" in doc:
            if "seed_ids" in meta and (
                not isinstance(meta["seed_ids"], list) or not all(type(s) is int for s in meta["seed_ids"])
            ):
                raise ValueError("Invalid benchmark seeds")
            if not doc["cases"] or meta["dataset"] not in DATASET_LABELS:
                raise ValueError("Expected a nonempty benchmark")
            for case in doc["cases"]:
                if case["backend"] not in ("cpu", "cuda") or case["batch"] < 1:
                    raise ValueError("Invalid benchmark backend or batch")
                if isinstance(case["sparsity"], bool) or not 0 < case["sparsity"] <= 1:
                    raise ValueError("Invalid keep fraction")
                if not all(isinstance(name, str) for name in case.get("excluded", [])):
                    raise ValueError("Invalid method exclusions")
                for name, measurement in case["timings"].items():
                    if not name.replace("_", "").isalnum():
                        raise ValueError("Invalid method")
                    if "device" in measurement:
                        us = measurement["device"]["median_us"]
                        if not math.isfinite(us) or us <= 0:
                            raise ValueError("Invalid device latency")
                    for field in ("median_us", "p95_us", "images_per_second"):
                        value = measurement["wall"][field]
                        if not math.isfinite(value) or value <= 0:
                            raise ValueError("Invalid latency")
            return "benchmark", doc
        if (
            not doc["runs"]
            or not isinstance(meta["hidden_dims"], list)
            or not meta["hidden_dims"]
            or any(type(w) is not int or w < 1 for w in meta["hidden_dims"])
            or type(meta["epochs"]) is not int
            or meta["epochs"] < 1
        ):
            raise ValueError("No completed runs in this file")
        for row in doc["runs"]:
            if (
                row["dataset"] not in DATASET_LABELS
                or isinstance(row["sparsity"], bool)
                or not 0 < row["sparsity"] <= 1
                or type(row["seed"]) is not int
                or len(row["curve"]) != meta["epochs"]
                or len(row["layer_active"]) != len(meta["hidden_dims"])
                or not 0 < row["effective_macs"] <= row["dense_macs"]
                or not 0 <= row["final_acc"] <= 1
                or not all(0 <= n <= 1 for n in row["curve"] + row["layer_active"])
            ):
                raise ValueError("Invalid study case")
            if row.get("latency_us") is not None:
                for key in ("dense", "sparse_aware"):
                    n = row["latency_us"][key]
                    if not math.isfinite(n) or n <= 0:
                        raise ValueError("Invalid CPU latency")
        summary = summarize(doc["runs"])
        return "study", {**doc, "summary": summary}
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("Unrecognized or incomplete Sparsity Lab results") from error


def study_rows(doc, ds):
    records = []
    for fraction, stats in sorted(doc["summary"][ds].items(), key=lambda item: -float(item[0])):
        latency = stats.get("latency_us") or {}
        records.append(
            {
                "Activation": label(fraction),
                "Seeds": stats["seeds"],
                "Accuracy (%)": round(stats["acc_mean"] * 100, 3),
                "SD (pp)": None if stats["acc_std"] is None else round(stats["acc_std"] * 100, 3),
                "Paired Δ (pp)": None if stats["delta_pp"] is None else round(stats["delta_pp"], 3),
                "Pairs": stats["paired_seeds"],
                "Modeled MACs (%)": round(stats["effective_mac_fraction"] * 100, 2),
                "Dense CPU (µs)": latency.get("dense"),
                "Indexed CPU (µs)": latency.get("sparse_aware"),
                "Timed seeds": stats["latency_seeds"],
            }
        )
    return records


def benchmark_rows(doc, backend, batch):
    return [
        {
            "Activation": label(case["sparsity"]),
            "Path": name,
            "Median (µs)": timing["wall"]["median_us"],
            "p95 (µs)": timing["wall"]["p95_us"],
            "Images/s": timing["wall"]["images_per_second"],
            "GPU median (µs)": timing.get("device", {}).get("median_us"),
        }
        for case in doc["cases"]
        if case["backend"] == backend and case["batch"] == batch
        for name, timing in case["timings"].items()
    ]


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def training_args(settings, out):
    """Every visible training control is represented on the command line."""
    return [
        "--datasets",
        settings["dataset"],
        "--device",
        settings["device"],
        "--epochs",
        str(settings["epochs"]),
        "--seeds",
        str(settings["seeds"]),
        "--seed-start",
        str(settings["seed"]),
        "--sparsity",
        "1",
        str(settings["keep"] / 100),
        "--hidden-dims",
        *map(str, settings["widths"]),
        "--batch-size",
        str(settings["batch"]),
        "--lr",
        str(settings["lr"]),
        "--dropout",
        str(settings["dropout"]),
        "--validation-size",
        str(settings["holdout"]),
        "--input-features",
        str(settings["features"]),
        "--out",
        str(out),
        "--checkpoints",
    ]
