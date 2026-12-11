"""Measure BF16 as a distinct numerical trade-off on the exact FP32 evaluation split."""

import argparse
import math
import time
from copy import deepcopy
from pathlib import Path
from statistics import mean, median, stdev

import torch

from sparsity_lab.benchmark import restore, run_blocks
from sparsity_lab.compare import read_cases
from sparsity_lab.records import digest, run_lock, save_json
from sparsity_lab.study import dataset_hashes, load


def accuracy_changes(reference, candidate, labels):
    if (
        reference.ndim != 2
        or reference.shape != candidate.shape
        or labels.shape != (len(reference),)
        or not len(reference)
    ):
        raise ValueError("Expected paired logits and one label per example")
    if not (reference.isfinite().all() and candidate.isfinite().all()):
        raise FloatingPointError("Invalid logits")
    a, b = reference.argmax(1), candidate.argmax(1)
    right_a, right_b = a == labels, b == labels
    lost = int((right_a & ~right_b).sum())
    gained = int((right_b & ~right_a).sum())
    return {
        "examples": len(labels),
        "fp32_pct": 100 * int(right_a.sum()) / len(labels),
        "bf16_pct": 100 * int(right_b.sum()) / len(labels),
        "delta_pp": 100 * (gained - lost) / len(labels),
        "lost": lost,
        "gained": gained,
        "changed_predictions": int((a != b).sum()),
        "max_logit_error": float((reference - candidate).abs().max()),
    }


def forwards(model):
    if model.training or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Expected an FP32 evaluation model")
    converted = deepcopy(model).bfloat16()
    selected = getattr(model, "columns", None)
    cols = None if selected is None else torch.tensor(selected, device=next(model.parameters()).device)

    def prepare(x):
        return x if cols is None else x.index_select(1, cols)

    return {
        "fp32": lambda x: model(prepare(x)),
        "bf16": lambda x: converted(prepare(x).bfloat16()).float(),
    }


@torch.inference_mode()
def check_reference(model, images, labels, row):
    """Reproduce the original evaluation shape before varying batch size and precision."""
    device = next(model.parameters()).device
    selected = getattr(model, "columns", None)
    inputs = images.to(device)
    if selected is not None:
        inputs = inputs.index_select(1, torch.tensor(selected, device=device))
    outputs = torch.cat([model(batch) for batch in inputs.split(2000)])
    score = int((outputs.argmax(1).cpu() == labels).sum()) / len(labels)
    if len(labels) != row["evaluation_samples"] or score != row["final_acc"] or not outputs.isfinite().all():
        raise ValueError("Could not reproduce the study's FP32 final accuracy")


@torch.inference_mode()
def measure_precision(model, images, labels, batch, args):
    methods = forwards(model)
    data = images.pin_memory()
    # Accuracy includes the last partial batch. Latency uses fixed shapes only.
    logits = {}
    peaks = {}
    for name, fn in methods.items():
        logits[name] = torch.cat([fn(x.cuda(non_blocking=True)) for x in data.split(batch)]).cpu()
    changes = accuracy_changes(logits["fp32"], logits["bf16"], labels)
    x = data[:batch].cuda()
    out = torch.empty((batch, model.config.output_dim), pin_memory=True)
    batches = data[: len(data) // batch * batch].view(-1, batch, data.shape[1])
    for name, fn in methods.items():
        torch.cuda.reset_peak_memory_stats()
        start_bytes = torch.cuda.memory_allocated()
        fn(x)
        torch.cuda.synchronize()
        peaks[name] = torch.cuda.max_memory_allocated() - start_bytes
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def sample(name, i):
        src = batches[i % len(batches)]
        fn = methods[name]
        t0 = time.perf_counter_ns()
        x.copy_(src, non_blocking=True)
        start.record()
        output = fn(x)
        end.record()
        out.copy_(output, non_blocking=True)
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - t0) / 1000, start.elapsed_time(end) * 1000

    timing, readings = run_blocks(list(methods), sample, args, batch, True)
    return {
        "batch": batch,
        "quality": changes,
        "timings": timing,
        "extra_forward_bytes": peaks,
        "pre_block_util_pct_temp_c_sm_mhz_power_w": readings,
    }


def reduce_precision(cases, blocks, margin):
    changes = [row["quality"]["delta_pp"] for row in cases]
    pairs = [row["timings"]["bf16"]["vs_matched"] for row in cases]
    return {
        "seeds": [r["seed"] for r in cases],
        "delta_pp": mean(changes),
        "delta_sd_pp": stdev(changes) if len(changes) > 1 else None,
        "within_mean_margin": mean(changes) >= -margin - 1e-10,
        "latency_screen": len(cases) >= 3
        and blocks >= 5
        and all(p["wins_over_noise"] >= math.ceil(0.8 * blocks) and p["p95_ratio"] <= 1.05 for p in pairs),
        "changed_predictions": sum(r["quality"]["changed_predictions"] for r in cases),
        "examples": sum(r["quality"]["examples"] for r in cases),
        "wall_us": {k: median(r["timings"][k]["wall"]["median_us"] for r in cases) for k in ("fp32", "bf16")},
    }


def run(args):
    if args.out.exists():
        raise FileExistsError("Choose a fresh output path")
    (meta, rows, _), sha = read_cases(args.study)
    if not meta["checkpoints"] or meta["precision"] != "float32":
        raise ValueError("Expected an FP32 study with saved checkpoints")
    if meta["validation_size"] and meta["split_seed"] != 2026:
        raise ValueError("Unsupported validation split")
    if min(args.warmup, args.blocks, args.samples, *args.batches) < 1 or len(set(args.batches)) != len(
        args.batches
    ):
        raise ValueError("Invalid timing counts or batch sizes")
    if not math.isfinite(args.margin) or args.margin < 0:
        raise ValueError("Expected a finite nonnegative margin in percentage points")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Native BF16 support on CUDA is required")
    torch.set_float32_matmul_precision("highest")
    actual = dataset_hashes(
        argparse.Namespace(
            datasets=meta["datasets"], data=args.data, validation_size=meta["validation_size"], offline=True
        )
    )
    if actual != meta["dataset_sha256"]:
        raise ValueError("Dataset fingerprint mismatch")
    report = {
        "precision_schema": 1,
        "complete": False,
        "study_sha256": sha,
        "source_sha256": digest(__file__),
        "benchmark_sha256": digest(Path(__file__).with_name("benchmark.py")),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "evaluation": meta["evaluation"],
        "hidden_dims": meta["hidden_dims"],
        "input_features": meta["input_features"],
        "blocks": args.blocks,
        "samples": args.samples,
        "warmup": args.warmup,
        "batches": args.batches,
        "margin_pp": args.margin,
        "protocol": (
            "FP32 pinned host input to FP32 host logits. Casts included. Full split per batch size. "
            "Extra forward bytes exclude resident weights and input buffers. FP32 checked at study batch 2000."
        ),
        "cases": [],
        "summary": [],
    }
    for dataset in meta["datasets"]:
        images, labels = load(dataset, "cpu", args.data, meta["validation_size"], download=False)[2:]
        if max(args.batches) > len(images):
            raise ValueError("Batch exceeds the evaluation set")
        for fraction in meta["sparsity"]:
            for batch in args.batches:
                group = []
                common = {"dataset": dataset, "sparsity": fraction, "batch": batch}
                for seed in meta["seed_ids"]:
                    row = rows[dataset, fraction, seed]
                    model = restore(args.study, row, "cuda")
                    if batch == args.batches[0]:
                        check_reference(model, images, labels, row)
                    result = measure_precision(model, images, labels, batch, args)
                    group.append({**common, "seed": seed, "weights_sha256": row["weights_sha256"], **result})
                    del model
                report["cases"].extend(group)
                summary = reduce_precision(group, args.blocks, args.margin)
                report["summary"].append({**common, **summary})
                save_json(args.out, report)
                print(
                    dataset, fraction, batch, f"{summary['delta_pp']:+.3f} pp", summary["wall_us"], flush=True
                )
    report["complete"] = True
    save_json(args.out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 32, 128, 512])
    args = parser.parse_args()
    with run_lock(args.out):
        run(args)


if __name__ == "__main__":
    main()
