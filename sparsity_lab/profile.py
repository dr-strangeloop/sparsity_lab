"""Profile individual CUDA operations on precomputed, device-resident study inputs."""

import argparse
import json
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sparsity_lab.benchmark import restore
from sparsity_lab.experiment import keep_count
from sparsity_lab.inference import capture, folded_tensors, select
from sparsity_lab.records import digest, save_json
from sparsity_lab.study import dataset_hashes, load


def time_operation(operation, x, repeats=100, blocks=5):
    """Steady-state microseconds per call, with one synchronization per block."""
    if min(repeats, blocks) < 1:
        raise ValueError("Expected positive repetitions and blocks")
    first = operation(x)
    graph = capture(operation, x)
    torch.testing.assert_close(graph(x), first, rtol=1e-4, atol=1e-5)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    measurements = {name: [] for name in ("eager", "graph")}
    methods = [("eager", operation), ("graph", graph)]
    for block in range(blocks):
        for name, fn in methods if block % 2 == 0 else methods[::-1]:
            for _ in range(10):
                fn(x)
            torch.cuda.synchronize()
            before = time.perf_counter_ns()
            start.record()
            for _ in range(repeats):
                fn(x)
            end.record()
            end.synchronize()
            wall = (time.perf_counter_ns() - before) / 1000 / repeats
            measurements[name].append((wall, start.elapsed_time(end) * 1000 / repeats))
    return {
        name: {
            "wall_us": float(np.median([wall for wall, _ in values])),
            "event_us": float(np.median([device for _, device in values])),
            "wall_blocks_us": [wall for wall, _ in values],
            "event_blocks_us": [device for _, device in values],
        }
        for name, values in measurements.items()
    }


@torch.inference_mode()
def profile_case(model, images, repeats, blocks, triton=False):
    """Inputs and indices for each isolated stage are prepared outside its timer."""
    fraction = model.config.sparsity
    layers = folded_tensors(model)
    results = []

    def record(layer, name, fn, arg):
        results.append({"layer": layer, "operation": name, **time_operation(fn, arg, repeats, blocks)})

    h = images
    if getattr(model, "columns", None) is not None:
        columns = torch.tensor(model.columns, device=h.device)
        record(0, "input_columns", lambda x: x.index_select(1, columns), h)
        h = h.index_select(1, columns)
    for i, (w, b) in enumerate(layers):
        record(i, "linear", lambda x, w=w, b=b: F.linear(x, w, b), h)
        z = F.linear(h, w, b)
        if i == len(layers) - 1:
            break
        k = keep_count(z.shape[-1], fraction)
        record(i, "relu", torch.relu, z)
        h = select(z, k, "sort")
        if fraction == 1:
            continue
        record(i, "stable_topk", lambda x, k=k: select(x, k, "sort"), z)
        if triton:
            from sparsity_lab.spark_kernels import positive_topk

            torch.testing.assert_close(positive_topk(z, k), h, rtol=0, atol=0)
            record(i, "triton_topk", lambda x, k=k: positive_topk(x, k), z)
        pos = z.relu()

        def compact(x, k=k):
            idx = x.argsort(dim=-1, descending=True, stable=True)[:, :k]
            return idx, x.gather(1, idx).unsqueeze(1)

        record(i, "indices_values", compact, pos)
        indices, values = compact(pos)
        wt = layers[i + 1][0].t().contiguous()
        selected = wt[indices]
        record(i + 1, "gather_rows", lambda idx, wt=wt: wt[idx], indices)
        record(i + 1, "compact_bmm", lambda rows, values=values: torch.bmm(values, rows), selected)
        product = torch.bmm(values, selected).squeeze(1)
        record(i + 1, "add_bias", lambda x, b=layers[i + 1][1]: x + b, product)
        del selected, product
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "fashion"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--sparsity", type=float, nargs="+", default=[1.0, 0.3, 0.1])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 32, 128, 512])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--triton", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    doc = json.loads(args.study.read_text())
    meta = doc["meta"]
    hashes = dataset_hashes(
        argparse.Namespace(
            datasets=[args.dataset], data=args.data, offline=True, validation_size=meta["validation_size"]
        )
    )
    if hashes[args.dataset] != meta["dataset_sha256"][args.dataset]:
        parser.error("Dataset fingerprint mismatch")
    images = load(args.dataset, "cuda", args.data, meta["validation_size"], download=False)[2]
    if min(args.batches) < 1 or max(args.batches) > len(images):
        parser.error("Invalid batch sizes")
    cases = {r["sparsity"]: r for r in doc["runs"] if r["dataset"] == args.dataset and r["seed"] == args.seed}
    if not set(args.sparsity) <= cases.keys():
        parser.error("Requested checkpoint missing")
    torch.set_float32_matmul_precision("highest")
    report = {
        "study_sha256": digest(args.study),
        "profile_sha256": digest(__file__),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "triton": version("triton") if args.triton else None,
        "protocol": "Warm repeated device inputs. Event spans include dispatch gaps. Stages are independent.",
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "dataset": args.dataset,
        "seed": args.seed,
        "repeats": args.repeats,
        "blocks": args.blocks,
        "cases": [],
    }
    for fraction in args.sparsity:
        model = restore(args.study, cases[fraction], "cuda")
        for batch in args.batches:
            ops = profile_case(model, images[:batch], args.repeats, args.blocks, args.triton)
            report["cases"].append({"sparsity": fraction, "batch": batch, "operations": ops})
            save_json(args.out, report)
            print(f"Profiled {len(ops)} stages at keep={fraction} batch={batch}", flush=True)


if __name__ == "__main__":
    main()
