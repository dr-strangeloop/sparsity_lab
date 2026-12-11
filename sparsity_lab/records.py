"""Portable study records. No GPU or model imports are needed to analyze a run."""

import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def atomic_write(path, write):
    """Write beside the target so a crash cannot leave a half-written result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            write(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def save_json(path, payload):
    data = json.dumps(payload, indent=2, allow_nan=False).encode() + b"\n"
    atomic_write(path, lambda f: f.write(data))


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def run_lock(out):
    """Release on process exit, including crashes. Keep the lock inode stable."""
    import fcntl

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(out.suffix + ".lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another study owns {out}") from error
        yield


def case_id(dataset, fraction, seed):
    return f"{dataset}-k{fraction}-s{seed}"


def summarize(runs):
    groups = {}
    for run in runs:
        by_seed = groups.setdefault(run["dataset"], {}).setdefault(str(float(run["sparsity"])), {})
        if run["seed"] in by_seed:
            raise ValueError("Duplicate seed within one setting")
        by_seed[run["seed"]] = run
    summary = {}
    for dataset, settings in groups.items():
        baseline = settings.get("1.0", {})
        summary[dataset] = {}
        for fraction, indexed in settings.items():
            rows = list(indexed.values())
            acc = np.array([r["final_acc"] for r in rows])
            paired = [
                100 * (r["final_acc"] - baseline[s]["final_acc"]) for s, r in indexed.items() if s in baseline
            ]
            lat = [r["latency_us"] for r in rows if r.get("latency_us")]
            summary[dataset][fraction] = {
                "acc_mean": float(acc.mean()),
                "acc_std": float(acc.std(ddof=1)) if len(rows) > 1 else None,
                "curve_mean": np.mean([r["curve"] for r in rows], axis=0).tolist(),
                "effective_mac_fraction": float(
                    np.mean([r["effective_macs"] / r["dense_macs"] for r in rows])
                ),
                "layer_active_mean": np.mean([r["layer_active"] for r in rows], axis=0).tolist(),
                "latency_us": {k: float(np.median([t[k] for t in lat])) for k in lat[0]} if lat else None,
                "latency_seeds": len(lat),
                "seeds": len(rows),
                "paired_seeds": len(paired),
                "delta_pp": float(np.mean(paired)) if paired else None,
                "delta_std_pp": float(np.std(paired, ddof=1)) if len(paired) > 1 else None,
            }
    return summary


def manifest(meta, runs):
    selected = {}
    for r in runs:
        columns = r.get("columns")
        if columns is not None:
            if (
                len(columns) != meta.get("input_features", 784)
                or sorted(set(columns)) != columns
                or not all(type(c) is int and 0 <= c < 784 for c in columns)
            ):
                raise ValueError("Invalid input columns")
            signature = hashlib.sha256(json.dumps(columns).encode()).hexdigest()
            if selected.setdefault(r["dataset"], signature) != signature:
                raise ValueError("Input columns changed between cases")
        elif meta.get("input_features", 784) != 784:
            raise ValueError("Missing input columns")
    done = {case_id(r["dataset"], r["sparsity"], r["seed"]) for r in runs}
    missing = [
        case_id(ds, f, s)
        for ds in meta["datasets"]
        for f in meta["sparsity"]
        for s in meta["seed_ids"]
        if case_id(ds, f, s) not in done
    ]
    return {
        "schema_version": 3,
        "meta": meta,
        "summary": summarize(runs),
        "column_sha256": selected,
        "runs": runs,
        "missing": missing,
        "complete": not missing,
    }


def resume_runs(out, meta, resume):
    """Refuse mismatched, incomplete or corrupted records before skipping any work."""
    out = Path(out)
    if not out.exists():
        return []
    if not resume:
        raise FileExistsError(f"{out} exists. Choose another --out or pass --resume")
    doc = json.loads(out.read_text())
    try:
        return _checked_runs(out, meta, doc)
    except (KeyError, TypeError, AttributeError, IndexError, ZeroDivisionError) as error:
        raise ValueError("Invalid completed case or result structure") from error


def _checked_runs(out, meta, doc):
    if doc.get("schema_version") != 3 or doc.get("meta") != meta:
        raise ValueError("Resume requires the same configuration, software and device")
    runs = doc["runs"]
    if not isinstance(runs, list):
        raise ValueError("Invalid run list")
    for r in runs:
        if (
            r["dataset"] not in meta["datasets"]
            or r["sparsity"] not in meta["sparsity"]
            or r["seed"] not in meta["seed_ids"]
            or len(r["curve"]) != meta["epochs"]
            or r["final_acc"] != r["curve"][-1]
            or not all(0 <= v <= 1 for v in r["curve"])
            or len(r["layer_active"]) != len(meta["hidden_dims"])
            or not 0 < r["effective_macs"] <= r["dense_macs"]
            or ("weights_sha256" in r) != meta["checkpoints"]
            or ("latency_us" in r) != meta["cpu_latency"]
            or not all(0 <= v <= 1 for v in r["layer_active"])
        ):
            raise ValueError("Invalid completed case")
        if meta["cpu_latency"]:
            lat = r["latency_us"]
            if set(lat) != {"dense", "sparse_aware"} or not all(
                math.isfinite(v) and v > 0 for v in lat.values()
            ):
                raise ValueError("Invalid latency measurements")
        if meta["checkpoints"]:
            expected = case_id(r["dataset"], r["sparsity"], r["seed"]) + ".pt"
            path = out.parent / (out.name + ".weights") / expected
            if not path.is_file() or digest(path) != r.get("weights_sha256"):
                raise ValueError(f"Missing or changed weights for {expected}")
    if doc != manifest(meta, runs):
        raise ValueError("Inconsistent summary or coverage. Preserve the file and choose a new output")
    return runs
