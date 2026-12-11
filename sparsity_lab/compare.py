"""Compare completed architecture screens using the same split, training protocol and seeds."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from sparsity_lab.records import manifest, save_json

PROTOCOL = (
    "datasets",
    "dataset_sha256",
    "seed_ids",
    "epochs",
    "batch_size",
    "lr",
    "dropout",
    "weight_decay",
    "evaluation",
    "validation_size",
    "split_seed",
    "selection",
    "optimizer",
    "train_graph",
    "precision",
    "device",
    "gpu",
    "torch",
    "torchvision",
    "source_sha256",
    "numpy",
    "python",
    "cuda",
    "cpu",
    "blas",
)


VARIABLE = {"input_features", "hidden_dims", "sparsity", "checkpoints", "cpu_latency"}


def read_cases(path):
    raw = path.read_bytes()
    try:
        return checked_cases(json.loads(raw), path), hashlib.sha256(raw).hexdigest()
    except (KeyError, TypeError, AttributeError, IndexError, ZeroDivisionError) as exc:
        raise ValueError(f"Malformed study in {path.name}") from exc


def checked_cases(doc, path):
    if doc.get("schema_version") != 3 or not doc.get("complete") or doc.get("missing"):
        raise ValueError(f"Expected a complete v3 study in {path.name}")
    meta = doc["meta"]
    required = {*PROTOCOL, *VARIABLE}
    absent = required - meta.keys()
    if absent:
        raise ValueError(f"Missing protocol keys in {path.name}: {sorted(absent)}")
    nullable = {"gpu", "cuda", "split_seed"}
    if any(meta[key] is None for key in required - nullable):
        raise ValueError(f"Null protocol field in {path.name}")
    for field in ("datasets", "sparsity", "seed_ids"):
        if len(set(meta[field])) != len(meta[field]):
            raise ValueError(f"Duplicate {field} in {path.name}")
    wanted = {(d, f, s) for d in meta["datasets"] for f in meta["sparsity"] for s in meta["seed_ids"]}
    rows = {(r["dataset"], r["sparsity"], r["seed"]): r for r in doc["runs"]}
    if not wanted or wanted != rows.keys() or len(rows) != len(doc["runs"]):
        raise ValueError(f"Missing or duplicate cases in {path.name}")
    for r in rows.values():
        if (
            not all(0 <= value <= 1 for value in r["curve"])
            or len(r["layer_active"]) != len(meta["hidden_dims"])
            or not all(0 <= value <= 1 for value in r["layer_active"])
            or r["final_acc"] != r["curve"][-1]
            or len(r["curve"]) != meta["epochs"]
            or not math.isfinite(r["dense_macs"])
            or not 0 < r["effective_macs"] <= r["dense_macs"]
        ):
            raise ValueError(f"Invalid run in {path.name}")
    if doc != manifest(meta, doc["runs"]):
        raise ValueError(f"Inconsistent summary or columns in {path.name}")
    return meta, rows, doc["column_sha256"]


def protocol_of(meta):
    result = {key: val for key, val in meta.items() if key not in VARIABLE}
    result["seed_ids"] = sorted(meta["seed_ids"])
    result["datasets"] = sorted(meta["datasets"])
    return result


def paired_summary(rows, controls):
    values = [100 * row["final_acc"] for row in rows]
    changes = [100 * (row["final_acc"] - ref["final_acc"]) for row, ref in zip(rows, controls, strict=True)]
    return {
        "accuracy_pct": mean(values),
        "accuracy_sd_pp": stdev(values) if len(values) > 1 else None,
        "delta_pp": mean(changes),
        "delta_sd_pp": stdev(changes) if len(changes) > 1 else None,
        "paired_deltas_pp": changes,
        "dense_macs": rows[0]["dense_macs"],
        "modeled_macs": mean(row["effective_macs"] for row in rows),
        "modeled_ratio_to_control": mean(
            row["effective_macs"] / ref["effective_macs"] for row, ref in zip(rows, controls, strict=True)
        ),
    }


def compare(baseline, alternatives, margin=0.2):
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Margin must be a nonnegative number of percentage points")
    control_data = read_cases(baseline)
    (base, controls, _), _ = control_data
    if 1.0 not in base["sparsity"]:
        raise ValueError("Baseline must include ReLU")
    protocol = protocol_of(base)
    results, hashes, columns, seen = [], {}, {}, set()
    for path in [baseline, *alternatives]:
        (meta, rows, selected), sha = control_data if path == baseline else read_cases(path)
        actual = protocol_of(meta)
        different = sorted(
            key
            for key in actual.keys() | protocol.keys()
            if key not in actual or key not in protocol or actual[key] != protocol[key]
        )
        if different:
            raise ValueError(f"Incompatible protocol in {path.name}: {', '.join(different)}")
        if path.name in hashes:
            raise ValueError(f"Duplicate filename {path.name}")
        hashes[path.name] = sha
        columns[path.name] = selected
        for fraction in meta["sparsity"]:
            identity = (meta.get("input_features", 784), tuple(meta["hidden_dims"]), fraction)
            if identity in seen:
                raise ValueError(f"Repeated experimental setting {identity}")
            seen.add(identity)
            scores = {}
            for dataset in meta["datasets"]:
                candidates = [rows[dataset, fraction, s] for s in protocol["seed_ids"]]
                refs = [controls[dataset, 1.0, s] for s in protocol["seed_ids"]]
                scores[dataset] = paired_summary(candidates, refs)
            results.append(
                {
                    "study": path.name,
                    "features": identity[0],
                    "hidden_dims": meta["hidden_dims"],
                    "keep": fraction,
                    "datasets": scores,
                    "within_mean_margin": all(
                        score["delta_pp"] >= -margin - 1e-10 for score in scores.values()
                    ),
                }
            )
    return {
        "baseline": baseline.name,
        "margin_pp": margin,
        "protocol": protocol,
        "input_sha256": hashes,
        "column_sha256": columns,
        "settings": results,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("studies", type=Path, nargs="*")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Choose a new output path")
    result = compare(args.baseline, args.studies, args.margin)
    save_json(args.out, result)
    for row in result["settings"]:
        marker = "within margin" if row["within_mean_margin"] else "outside margin"
        scores = " ".join(
            f"{ds} {r['accuracy_pct']:.3f}% ({r['delta_pp']:+.3f} pp)" for ds, r in row["datasets"].items()
        )
        print(f"{row['study']} keep={row['keep']}: {scores} {marker}")


if __name__ == "__main__":
    main()
