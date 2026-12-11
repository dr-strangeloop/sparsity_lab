"""Measure the first-layer skip on nested synthetic images. Run against an installed wheel."""

import argparse
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

from sparsity_lab.benchmark import parity, restore, run_blocks
from sparsity_lab.compare import read_cases
from sparsity_lab.native import provenance
from sparsity_lab.records import save_json
from sparsity_lab.report import paired_evidence
from sparsity_lab.study import DATASETS, fold


def inputs():
    rng = np.random.default_rng(2026)
    # Each row has a fixed random permutation and nonzero levels. Increase only the support.
    ranks = rng.random((1000, 784)).argsort(axis=1, kind="stable")
    levels = rng.integers(1, 256, ranks.shape, dtype=np.uint8)
    for pct in range(0, 101, 10):
        count = round(784 * pct / 100)
        yield count, np.where(ranks < count, levels, np.uint8(0))


@torch.inference_mode()
def measure(study):
    from sparsity_lab_native import Network

    (meta, rows, _), sha = read_cases(study)
    if meta["input_features"] != 784 or not meta["checkpoints"] or 1.0 not in meta["sparsity"]:
        raise ValueError("Expected a full-input ReLU study with checkpoints")
    opts = argparse.Namespace(blocks=10, samples=100, warmup=50)
    out = {
        "study_sha256": sha,
        "native_build": provenance(),
        "seeds": meta["seed_ids"],
        "hidden_dims": meta["hidden_dims"],
        "protocol": vars(opts),
        "groups": [],
    }
    for ds in meta["datasets"]:
        _, mean, std = DATASETS[ds]
        table = ((torch.arange(256, dtype=torch.float32) / 255 - mean) / std).numpy()
        cases = []
        for seed in meta["seed_ids"]:
            row = rows[ds, 1.0, seed]
            model = restore(study, row, "cpu")
            params = [(np.ascontiguousarray(w.T), b) for w, b in fold(model)]
            methods = {
                name: Network(params, meta["hidden_dims"], True, skip, float(table[0]), True)
                for name, skip in (("hidden", False), ("both", True))
            }
            cases.append((seed, model, methods, row["weights_sha256"]))

        for count, images in inputs():
            xs = table[images]
            checks, pairs = [], []
            for seed, model, methods, weight in cases:
                ref = torch.cat([model(x[None]) for x in torch.from_numpy(xs)]).numpy()
                scores = {k: parity(ref, np.stack([fn(x) for x in xs])) for k, fn in methods.items()}
                checks.append({"seed": seed, "weights_sha256": weight, "checks": scores})
                if not all(r["passed"] for r in scores.values()):
                    continue

                def sample(name, i, methods=methods, xs=xs):
                    x, fn = xs[i], methods[name]
                    start = time.perf_counter_ns()
                    fn(x)
                    return (time.perf_counter_ns() - start) / 1000, None

                result, _ = run_blocks(list(methods), sample, opts, 1, False)
                pairs.append(
                    {
                        "seed": seed,
                        "vs_hidden": result["both"]["vs_matched"],
                        **{k: v["wall"] for k, v in result.items()},
                    }
                )
            group = {"dataset": ds, "nonzero_pixels": count, "validation": checks, "timings": pairs}
            if len(pairs) == len(cases):
                group["gate"] = paired_evidence(pairs, "vs_hidden", opts.blocks)
                group["median_us"] = {k: median(r[k]["median_us"] for r in pairs) for k in ("hidden", "both")}
            print(ds, count, len(pairs), group.get("median_us"), flush=True)
            out["groups"].append(group)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    torch.set_num_threads(1)
    save_json(args.out, measure(args.study))
