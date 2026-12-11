"""Reduce complete, compatible seed-level benchmark files to a portable dashboard report."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from sparsity_lab.records import digest, save_json


def signature(meta):
    signature = {k: v for k, v in meta.items() if k not in {"seed", "native_build"}}
    if "native_build" in meta:
        signature["native_build"] = {k: v for k, v in meta["native_build"].items() if k != "noop_ns"}
    return signature


def key(case):
    return case["backend"], case["batch"], case["sparsity"]


def expected_cells(meta):
    return {
        (backend, batch, fraction)
        for backend in meta["backend"]
        for batch in ([1] if backend == "cpu" else meta["batches"])
        for fraction in meta["sparsity"]
    }


def reduction(rows, field):
    stats = [r[field] for r in rows]
    for r in stats:
        if not all(math.isfinite(r[k]) and r[k] > 0 for k in ("median_us", "p95_us", "images_per_second")):
            raise ValueError("Invalid timing")
    return {
        "median_us": median(r["median_us"] for r in stats),
        "p95_us": median(r["p95_us"] for r in stats),
        "images_per_second": median(r["images_per_second"] for r in stats),
        "seed_medians_us": [r["median_us"] for r in stats],
        "seed_p95_us": [r["p95_us"] for r in stats],
    }


def paired_evidence(rows, field, blocks):
    """A robustness screen, not a statistical significance test."""
    pairs = [r[field] for r in rows]
    return {
        "gain_pct_by_seed": [r["median_paired_gain_pct"] for r in pairs],
        "wins_by_seed": [r["wins_over_noise"] for r in pairs],
        "p95_ratio_by_seed": [r["p95_ratio"] for r in pairs],
        "passes_latency_gate": len(pairs) >= 3
        and blocks >= 5
        and all(
            row["wins_over_noise"] >= math.ceil(0.8 * blocks) and row["p95_ratio"] <= 1.05 for row in pairs
        ),
    }


def aggregate_cell(cases, seeds, blocks):
    first = cases[0]
    if len({c["reference"] for c in cases}) != 1:
        raise ValueError("Different benchmark references across seeds")
    backend, batch, f = key(first)
    available = [set(r["timings"]) for r in cases]
    common = set.intersection(*available)
    excluded = sorted(set().union(*(set(r["excluded"]) for r in cases), *available) - common)
    result = {
        "backend": backend,
        "batch": batch,
        "sparsity": f,
        "reference": first["reference"],
        "excluded": excluded,
        "excluded_by_seed": {str(s): r["excluded"] for s, r in zip(seeds, cases, strict=True)},
        "failed_checks": {
            str(s): {name: check for name, check in r["checks"].items() if not check["passed"]}
            for s, r in zip(seeds, cases, strict=True)
            if r["excluded"]
        },
        "weights_sha256": [case["weights_sha256"] for case in cases],
        "timings": {},
    }
    for name in sorted(common):
        rows = [case["timings"][name] for case in cases]
        checks = [case["checks"][name] for case in cases]
        if any(not check["passed"] for check in checks):
            raise ValueError(f"Timed method failed parity: {name}")
        if any(len(r["wall"]["block_medians_us"]) != blocks for r in rows):
            raise ValueError("Wrong number of timing blocks")
        timing = {
            "wall": reduction(rows, "wall"),
            "max_abs_error": max(check["max_abs_error"] for check in checks),
            "min_agreement": min(check["agreement"] for check in checks),
            "examples_per_seed": [check["examples"] for check in checks],
        }
        if backend == "cuda":
            timing["device"] = reduction(rows, "device")
            timing["max_extra_forward_bytes"] = max(case["extra_forward_bytes"][name] for case in cases)
            if name.endswith("_graph"):
                if all("graph_persistent_bytes" in case for case in cases):
                    timing["max_persistent_bytes"] = max(
                        case["graph_persistent_bytes"][name] for case in cases
                    )
                timing["max_reserved_delta_bytes"] = max(
                    case["graph_reserved_delta_bytes"][name] for case in cases
                )
                timing["setup_seconds"] = [case["graph_setup_seconds"][name] for case in cases]
        if "timed_fallbacks" in rows[0]:
            timing["timed_fallbacks"] = [r["timed_fallbacks"] for r in rows]
            timing["reference_fallbacks"] = [check["reference_fallbacks"] for check in checks]
            if backend == "cuda":
                timing["warmup_fallbacks"] = [r["warmup_fallbacks"] for r in rows]
                timing["reference_batches"] = [check["reference_batches"] for check in checks]
                timing["fallback_batch_indices"] = [check["fallback_batch_indices"] for check in checks]
                timing["memory_probe_fell_back"] = [check["memory_probe_fell_back"] for check in checks]
        for field in (
            "vs_matched",
            "vs_own_eager",
            "vs_unfused",
            "vs_native_dense",
            "vs_numpy_dense",
            "vs_unoptimized",
            "vs_optimized_dense",
            "vs_fused_dense",
            "vs_compact",
            "vs_unguarded",
        ):
            if not all(field in r for r in rows):
                continue
            if field == "vs_matched":
                references = {r["matched_reference"] for r in rows}
                if len(references) != 1 or not references.issubset(common):
                    raise ValueError("Inconsistent paired comparison")
                timing["matched_reference"] = rows[0]["matched_reference"]
            timing[field] = paired_evidence(rows, field, blocks)
        result["timings"][name] = timing
    if backend == "cpu":
        result["raw_pixel_active"] = median(r["raw_pixel_active"] for r in cases)
    else:
        result["legacy_parity_all_seeds"] = all(r["legacy_vs_exact"]["passed"] for r in cases)
    return result


def aggregate(paths, study_path):
    study = json.loads(study_path.read_text())
    fingerprint = digest(study_path)
    if not study.get("complete"):
        raise ValueError("A completed study is required")
    source = {(r["dataset"], r["seed"], r["sparsity"]): r["weights_sha256"] for r in study["runs"]}
    config, by_seed, raw = None, {}, {}
    for path in paths:
        doc = json.loads(path.read_text())
        meta = doc["meta"]
        seed = meta["seed"]
        if config is None:
            config = signature(meta)
        if not doc.get("complete") or signature(meta) != config or meta["study_sha256"] != fingerprint:
            raise ValueError("Incomplete benchmark or incompatible study, hardware or protocol")
        if seed in by_seed:
            raise ValueError("Duplicate seed")
        rows = {key(row): row for row in doc["cases"]}
        if len(rows) != len(doc["cases"]) or rows.keys() != expected_cells(config):
            raise ValueError("Missing or duplicate benchmark cell")
        for case in rows.values():
            identity = meta["dataset"], seed, case["sparsity"]
            if identity not in source or case["weights_sha256"] != source[identity]:
                raise ValueError("Benchmark and study weights differ")
        by_seed[seed] = rows
        if path.name in raw:
            raise ValueError("Benchmark basenames must be unique")
        raw[path.name] = digest(path)
    seeds = sorted(by_seed)
    if not seeds or seeds != sorted(study["meta"]["seed_ids"]):
        raise ValueError("A separate complete benchmark is required for each study seed")
    cases = [
        aggregate_cell([by_seed[s][cell] for s in seeds], seeds, config["blocks"])
        for cell in sorted(expected_cells(config), key=lambda item: (item[0], item[1], -item[2]))
    ]
    return {
        "schema_version": 1,
        "complete": True,
        "meta": {
            **config,
            "seed_ids": seeds,
            "raw_sha256": raw,
            "aggregation": "Median of per-seed statistics. Only methods passing all seeds are shown.",
        },
        "cases": cases,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("files", type=Path, nargs="+")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Choose a new output path")
    result = aggregate(args.files, args.study)
    save_json(args.out, result)
    print(f"Saved {len(result['cases'])} complete cells to {args.out}")


if __name__ == "__main__":
    main()
