"""Pair the train-plus-evaluation wall times from two sets of completed studies."""

import argparse
import hashlib
import math
from pathlib import Path
from statistics import mean, median

from sparsity_lab.compare import read_cases
from sparsity_lab.records import case_id, digest, save_json

MODE = {"optimizer", "train_graph", "train_triton", "triton", "source_sha256"}


def selection_kernel(meta):
    return meta.get("train_triton", False) and min(meta["sparsity"]) < 1


def source_fingerprint(kernel):
    """Match the study fingerprint without importing PyTorch or requiring CUDA."""
    names = ["study.py", "experiment.py", "records.py"]
    if kernel:
        names.insert(0, "spark_kernels.py")
    h = hashlib.sha256()
    for name in names:
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def read_arm(paths):
    protocol, rows, files = None, {}, []
    for path in paths:
        (meta, runs, selected), sha = read_cases(path)
        current = {k: v for k, v in meta.items() if k != "seed_ids"}
        current["column_sha256"] = selected
        if protocol is None:
            protocol = current
        if current != protocol:
            raise ValueError("Inconsistent training modes or study settings within one group")
        if rows.keys() & runs.keys():
            raise ValueError("Duplicate file or training case")
        files.append({"name": path.name, "sha256": sha, "order": [case_id(*key) for key in runs]})
        for key, row in runs.items():
            elapsed = row.get("train_eval_seconds")
            peak = row.get("peak_allocated_bytes")
            if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Missing or invalid elapsed time")
            if meta["device"] == "cuda" and (type(peak) is not int or peak <= 0):
                raise ValueError("Missing or invalid CUDA memory measurement")
            if meta["checkpoints"]:
                weight = path.parent / (path.name + ".weights") / (case_id(*key) + ".pt")
                if not weight.is_file() or digest(weight) != row.get("weights_sha256"):
                    raise ValueError(f"Missing or changed weights for {case_id(*key)}")
        rows.update(runs)
    if not rows:
        raise ValueError("No study files")
    return protocol, rows, files


def compare_training(baseline, candidate):
    a, refs, ref_files = read_arm(baseline)
    b, alts, alt_files = read_arm(candidate)
    shared = {k: v for k, v in a.items() if k not in MODE}
    if refs.keys() != alts.keys() or shared != {k: v for k, v in b.items() if k not in MODE}:
        raise ValueError("Training comparisons require identical cases and non-mode settings")
    if sorted(f["order"] for f in ref_files) != sorted(f["order"] for f in alt_files):
        raise ValueError("Match the grouping and execution order of cases within each file")
    if selection_kernel(a) != selection_kernel(b):
        for arm in (a, b):
            if arm["source_sha256"] != source_fingerprint(selection_kernel(arm)):
                raise ValueError("Recompute this comparison at the source revision used for training")
    elif a["source_sha256"] != b["source_sha256"] or a.get("triton") != b.get("triton"):
        raise ValueError("Incompatible source or Triton version")

    groups = []
    seeds = sorted({seed for _, _, seed in refs})
    for ds in shared["datasets"]:
        for keep in shared["sparsity"]:
            paired = []
            for seed in seeds:
                left, right = refs[ds, keep, seed], alts[ds, keep, seed]
                x, y = left["train_eval_seconds"], right["train_eval_seconds"]
                paired.append(
                    {
                        "seed": seed,
                        "baseline_seconds": x,
                        "candidate_seconds": y,
                        "speedup": x / y,
                        "baseline_peak_bytes": left.get("peak_allocated_bytes"),
                        "candidate_peak_bytes": right.get("peak_allocated_bytes"),
                        "accuracy_delta_pp": 100 * (right["final_acc"] - left["final_acc"]),
                        "same_curve": left["curve"] == right["curve"],
                        "same_activity": left["layer_active"] == right["layer_active"],
                        "same_checkpoint_bytes": left["weights_sha256"] == right["weights_sha256"]
                        if shared["checkpoints"]
                        else None,
                    }
                )
            groups.append(
                {
                    "dataset": ds,
                    "sparsity": keep,
                    "pairs": paired,
                    "median_paired_speedup": median(r["speedup"] for r in paired),
                    "mean_delta_pp": mean(r["accuracy_delta_pp"] for r in paired),
                    "baseline_median_seconds": median(r["baseline_seconds"] for r in paired),
                    "candidate_median_seconds": median(r["candidate_seconds"] for r in paired),
                }
            )
    return {
        "protocol": shared,
        "baseline_mode": {k: a[k] for k in sorted(MODE & a.keys())},
        "candidate_mode": {k: b[k] for k in sorted(MODE & b.keys())},
        "baseline_files": ref_files,
        "candidate_files": alt_files,
        "boundary": (
            "Whole training and evaluation loop per case, including graph capture and in-loop compilation. "
            "Excludes dataset loading, checkpoint writes and CPU benchmarks."
        ),
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    result = compare_training(args.baseline, args.candidate)
    save_json(args.out, result)
    for row in result["groups"]:
        print(
            row["dataset"],
            row["sparsity"],
            f"{row['median_paired_speedup']:.3f}x",
            f"{row['mean_delta_pp']:+.3f} pp",
        )


if __name__ == "__main__":
    main()
