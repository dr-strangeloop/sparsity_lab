"""Matched CPU and CUDA inference from a saved study case. No training is timed."""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from sparsity_lab.experiment import ExperimentConfig, ResearchNet
from sparsity_lab.inference import (
    GuardedCompact,
    capture,
    compact_forward,
    dense_forward,
    folded_tensors,
    indexed_forward,
    input_skip,
    legacy_model,
    triton_model,
)
from sparsity_lab.records import case_id, digest, save_json
from sparsity_lab.study import DATASETS, dataset_hashes, fold, load, numpy_inference, with_columns


def distribution(samples, batch):
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Expected a positive finite blocks-by-samples matrix")
    med = float(np.median(values))
    return {
        "median_us": med,
        "p95_us": float(np.percentile(values, 95)),
        "images_per_second": batch * 1e6 / med,
        "block_medians_us": np.median(values, axis=1).tolist(),
        "block_p95_us": np.percentile(values, 95, axis=1).tolist(),
    }


def comparison(reference, candidate):
    ref = np.asarray(reference["block_medians_us"])
    alt = np.asarray(candidate["block_medians_us"])
    if ref.shape != alt.shape:
        raise ValueError("Block counts differ")
    gain = 100 * (1 - alt / ref)
    noise = float(100 * np.median(np.abs(ref - np.median(ref))) / np.median(ref))
    alt_noise = float(100 * np.median(np.abs(alt - np.median(alt))) / np.median(alt))
    return {
        "median_paired_gain_pct": float(np.median(gain)),
        "reference_mad_pct": noise,
        "candidate_mad_pct": alt_noise,
        "wins_over_noise": int((gain >= max(5.0, noise, alt_noise)).sum()),
        "p95_ratio": candidate["p95_us"] / reference["p95_us"],
    }


def parity(reference, candidate):
    a, b = np.asarray(reference), np.asarray(candidate)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Logits must be matching image-by-class matrices")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise FloatingPointError("Invalid inference output")
    agreement = float((a.argmax(1) == b.argmax(1)).mean())
    return {
        "examples": len(a),
        "max_abs_error": float(np.max(np.abs(a - b))),
        "agreement": agreement,
        "prediction_mismatches": int((a.argmax(1) != b.argmax(1)).sum()),
        "passed": bool(agreement == 1 and np.allclose(b, a, rtol=1e-4, atol=1e-5)),
    }


def restore(path, row, device):
    key = case_id(row["dataset"], row["sparsity"], row["seed"])
    weights = path.parent / (path.name + ".weights") / (key + ".pt")
    if digest(weights) != row["weights_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch for {key}")
    payload = torch.load(weights, weights_only=True, map_location="cpu")
    cfg = ExperimentConfig(**payload["config"])
    if (cfg.model_name, cfg.sparsity, cfg.seed) != (key, row["sparsity"], row["seed"]):
        raise ValueError("Mismatched model configuration")
    model = ResearchNet(cfg)
    model.load_state_dict(payload["state"])
    if payload.get("columns") != row.get("columns"):
        raise ValueError("Input column mismatch")
    model.columns = payload.get("columns")
    if model.columns is not None and len(model.columns) != cfg.input_dim:
        raise ValueError("Incorrect number of checkpoint columns")
    return model.eval().to(device)


def telemetry():
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,clocks.sm,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def block_order(names, block):
    """Balanced Latin square. One cycle puts each method in every position."""
    n = len(names)
    if not n:
        return []
    offsets = [(i + 1) // 2 if i % 2 else -i // 2 for i in range(n)]
    row = [names[(block + offset) % n] for offset in offsets]
    return row[::-1] if (block // n) % 2 else row


def run_blocks(names, sample, args, batch, gpu, after_warmup=None):
    wall = {k: [] for k in names}
    device = {k: [] for k in names}
    readings = []
    for name in names:
        for i in range(args.warmup):
            sample(name, i)
    if after_warmup:
        after_warmup()
    for block in range(args.blocks):
        if gpu:
            readings.append(telemetry())
        for name in block_order(names, block):
            pairs = [sample(name, block * args.samples + i) for i in range(args.samples)]
            wall[name].append([pair[0] for pair in pairs])
            if gpu:
                device[name].append([pair[1] for pair in pairs])
    results = {}
    for name in names:
        results[name] = {"wall": distribution(wall[name], batch)}
        if gpu:
            results[name]["device"] = distribution(device[name], batch)
    for name in names:
        ref = "legacy_model" if name.startswith("legacy_") else names[0]
        if name.endswith("_graph"):
            ref += "_graph"
        if ref in results and name != ref:
            results[name]["matched_reference"] = ref
            results[name]["vs_matched"] = comparison(results[ref]["wall"], results[name]["wall"])
        if name.endswith("_graph") and name[:-6] in results:
            results[name]["vs_own_eager"] = comparison(results[name[:-6]]["wall"], results[name]["wall"])
        if name.startswith("triton"):
            if name.startswith("triton_compact"):
                suffix = "_graph" if name.endswith("_graph") else ""
                for base, field in (
                    ("triton_model", "vs_fused_dense"),
                    ("triton_compact", "vs_compact"),
                    ("triton_compact_bn", "vs_unguarded"),
                ):
                    if field == "vs_unguarded" and name != "triton_compact_bn_guarded":
                        continue
                    if base + suffix in results and base + suffix != name:
                        results[name][field] = comparison(
                            results[base + suffix]["wall"], results[name]["wall"]
                        )
            unfused = name.replace("triton", "exact_threshold")
            if unfused in results:
                results[name]["vs_unfused"] = comparison(results[unfused]["wall"], results[name]["wall"])
        if name.startswith("native_") and name != "native_dense" and "native_dense" in results:
            results[name]["vs_native_dense"] = comparison(
                results["native_dense"]["wall"], results[name]["wall"]
            )
        if name.startswith("native_") and "dense" in results:
            results[name]["vs_numpy_dense"] = comparison(results["dense"]["wall"], results[name]["wall"])
        if name.endswith("_opt") and name[:-4] in results:
            results[name]["vs_unoptimized"] = comparison(results[name[:-4]]["wall"], results[name]["wall"])
        if name == "native_both_opt" and "native_dense_opt" in results:
            results[name]["vs_optimized_dense"] = comparison(
                results["native_dense_opt"]["wall"], results[name]["wall"]
            )
    return results, readings


def cpu_benchmark(model, images, dataset, args):
    layers = fold(model)
    f = model.config.sparsity
    _, mean, std = DATASETS[dataset]
    background = (torch.tensor(0.0) - mean).div(std).item()

    def torch_model(x):
        return model(torch.from_numpy(x).unsqueeze(0))[0].numpy()

    methods = {
        "torch_model": torch_model,
        "dense": numpy_inference(layers, f, False),
        "indexed": numpy_inference(layers, f, True),
        "input_skip": input_skip(layers, f, background),
    }
    native = {}
    if args.native:
        from sparsity_lab.native import native_methods

        native = native_methods(layers, f, background, optimized=getattr(args, "native_optimized", False))
        for fn in native.values():
            fn.reference = torch_model
        methods.update(native)
    columns = getattr(model, "columns", None)
    methods = {name: with_columns(fn, columns) for name, fn in methods.items()}
    xs = images.numpy()
    active = float(np.mean((xs if columns is None else xs[:, columns]) != background))
    refs = np.stack([methods["torch_model"](x) for x in xs])
    checks = {"torch_model": parity(refs, refs)}
    for name, fn in methods.items():
        if name != "torch_model":
            checks[name] = parity(refs, np.stack([fn(x) for x in xs]))
    for name, fn in native.items():
        checks[name]["reference_fallbacks"] = fn.fallbacks
    names = [k for k in methods if checks[k]["passed"]]

    def sample(name, i):
        x = xs[i % len(xs)]
        fn = methods[name]
        t0 = time.perf_counter_ns()
        fn(x)
        return (time.perf_counter_ns() - t0) / 1000, None

    def reset_counters():
        for fn in native.values():
            fn.fallbacks = 0

    timing, _ = run_blocks(names, sample, args, 1, False, reset_counters)
    for name, fn in native.items():
        if name in timing:
            timing[name]["timed_fallbacks"] = fn.fallbacks
    return {
        "backend": "cpu",
        "batch": 1,
        "reference": "torch_model",
        "checks": checks,
        "raw_pixel_active": active,
        "timings": timing,
    }


def cuda_benchmark(model, images, batch, args):
    """The wall clock includes pinned H2D, dispatch, D2H and synchronization."""
    count = len(images) // batch
    source_images = images.reshape(len(images), -1).contiguous().pin_memory()
    batches = source_images[: count * batch].reshape(count, batch, -1)
    x = batches[0].to("cuda")
    y = torch.empty((batch, model.config.output_dim), pin_memory=True)
    layers = folded_tensors(model)
    f = model.config.sparsity
    eager = dense_forward(layers, f)
    methods = {"model": model, "folded": eager}
    guarded = None
    guarded_name = "triton_compact_bn_guarded"
    if f != 1 and args.direct:
        methods = {
            "model": model,
            "legacy_model": legacy_model(model),
            "triton_model": triton_model(model),
            "triton_compact": compact_forward(model),
            "triton_compact_bn": compact_forward(model, fuse_norm=True),
        }
        if getattr(args, "guarded", False):
            guarded = GuardedCompact(methods["triton_compact_bn"], methods["triton_model"])
            methods[guarded_name] = guarded
    elif f != 1:
        if args.triton:
            methods["triton"] = dense_forward(layers, f, "triton")
        methods["legacy_model"] = legacy_model(model)
        methods["legacy_threshold"] = dense_forward(layers, f, "legacy")
        methods["exact_threshold"] = dense_forward(layers, f, "threshold")
        methods["indexed"] = indexed_forward(layers, f)
    if getattr(model, "columns", None) is not None:
        indices = torch.tensor(model.columns, device="cuda")
        methods = {
            name: (lambda batch, fn=fn: fn(batch.index_select(1, indices))) for name, fn in methods.items()
        }
    setup, persistent, reserved = {}, {}, {}
    if args.graphs:
        for name in list(methods):
            if name in ("legacy_threshold", guarded_name):
                continue
            start = time.perf_counter()
            allocated = torch.cuda.memory_allocated()
            before = torch.cuda.memory_reserved()
            methods[name + "_graph"] = capture(methods[name], x)
            torch.cuda.synchronize()
            setup[name + "_graph"] = time.perf_counter() - start
            persistent[name + "_graph"] = torch.cuda.memory_allocated() - allocated
            reserved[name + "_graph"] = torch.cuda.memory_reserved() - before

    fallback_batches = []

    def predictions(name, fn):
        output = []

        def predict(data):
            x.copy_(data)
            output.append(fn(x).cpu())
            if name == guarded_name and guarded.fallbacks > len(fallback_batches):
                fallback_batches.append(len(output) - 1)

        for data in batches:
            predict(data)
        # Keep graph shapes fixed while checking every requested image exactly once.
        tail = len(images) % batch
        if tail:
            predict(source_images[-batch:])
            output[-1] = output[-1][-tail:]
        return torch.cat(output).numpy()

    refs = predictions("model", methods["model"])
    legacy_refs = predictions("legacy_model", methods["legacy_model"]) if f != 1 else refs
    checks = {
        name: parity(legacy_refs if name.startswith("legacy_") else refs, predictions(name, fn))
        for name, fn in methods.items()
    }
    for name in ("triton_model", "triton_model_graph"):
        if name in checks:
            checks[name]["passed"] = checks[name]["max_abs_error"] == 0
    if guarded is not None:
        checks[guarded_name]["reference_fallbacks"] = guarded.fallbacks
        checks[guarded_name]["reference_batches"] = count + int(len(images) % batch != 0)
        checks[guarded_name]["fallback_batch_indices"] = fallback_batches
    names = [k for k in methods if checks[k]["passed"]]
    peaks = {}
    for name in names:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        methods[name](x)
        torch.cuda.synchronize()
        peaks[name] = torch.cuda.max_memory_allocated() - base
        if name == guarded_name:
            checks[name]["memory_probe_fell_back"] = guarded.fallbacks > len(fallback_batches)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def sample(name, i):
        source = batches[i % count]
        fn = methods[name]
        t0 = time.perf_counter_ns()
        x.copy_(source, non_blocking=True)
        start.record()
        output = fn(x)
        end.record()
        y.copy_(output, non_blocking=True)
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - t0) / 1000, start.elapsed_time(end) * 1000

    if guarded is not None:
        guarded.fallbacks = 0
    warmup_fallbacks = 0

    def after_warmup():
        nonlocal warmup_fallbacks
        if guarded is not None:
            warmup_fallbacks = guarded.fallbacks
            guarded.fallbacks = 0

    timing, readings = run_blocks(names, sample, args, batch, True, after_warmup)
    if guarded_name in timing:
        timing[guarded_name]["timed_fallbacks"] = guarded.fallbacks
        timing[guarded_name]["warmup_fallbacks"] = warmup_fallbacks
    return {
        "backend": "cuda",
        "batch": batch,
        "reference": "model",
        "checks": checks,
        "legacy_vs_exact": parity(refs, legacy_refs),
        "timings": timing,
        "graph_setup_seconds": setup,
        "extra_forward_bytes": peaks,
        "graph_persistent_bytes": persistent,
        "graph_reserved_delta_bytes": reserved,
        "pre_block_util_pct_temp_c_sm_mhz_power_w": readings,
    }


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--dataset", choices=DATASETS, default="mnist")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sparsity", type=float, nargs="+")
    ap.add_argument("--backend", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 32, 128, 512])
    ap.add_argument("--images", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument(
        "--blocks", type=int, default=13, help="13 completes a full order cycle for CUDA with Triton"
    )
    ap.add_argument("--graphs", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--triton", action="store_true", help="Benchmark the optional fused CUDA activation")
    ap.add_argument(
        "--direct", action="store_true", help="Compare unfolded Triton and direct compact CUDA paths"
    )
    ap.add_argument("--native", action="store_true", help="Benchmark the optional batch-one CPU extension")
    ap.add_argument("--guarded", action="store_true", help="Add an eager full-batch cutoff guard to --direct")
    ap.add_argument(
        "--native-optimized", action="store_true", help="Add paired CPU timing of optimized row selection"
    )
    return ap


@torch.inference_mode()
def run(args):
    if args.guarded and (not args.direct or "cuda" not in args.backend):
        raise ValueError("--guarded requires --direct and the CUDA backend")
    if args.native_optimized:
        if "cpu" not in args.backend:
            raise ValueError("--native-optimized requires the CPU backend")
        args.native = True
    if args.out.exists():
        raise FileExistsError(f"Choose a new output path. {args.out} already exists")
    if min(args.images, args.warmup, args.samples, args.blocks, *args.batches) < 1:
        raise ValueError("Image, repetition and batch counts must be positive")
    if "cuda" in args.backend and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Select --backend cpu explicitly for CPU only")
    if args.direct:
        if "cuda" not in args.backend:
            raise ValueError("--direct requires the CUDA backend")
        args.triton = True
    if args.triton:
        try:
            import triton
        except ImportError as error:
            raise ValueError("Install Triton in the CUDA environment or omit --triton") from error
    study = json.loads(args.study.read_text())
    meta = study["meta"]
    if not meta.get("checkpoints"):
        raise ValueError("Run the study with --checkpoints first")
    fractions = args.sparsity or meta["sparsity"]
    if args.guarded and not any(f < 1 for f in fractions):
        raise ValueError("--guarded requires a top-k setting")
    rows = {
        r["sparsity"]: r for r in study["runs"] if r["dataset"] == args.dataset and r["seed"] == args.seed
    }
    if not set(fractions) <= rows.keys():
        raise ValueError("Missing requested study case")
    actual = dataset_hashes(
        argparse.Namespace(
            datasets=[args.dataset], data=args.data, offline=True, validation_size=meta["validation_size"]
        )
    )
    if actual[args.dataset] != meta["dataset_sha256"][args.dataset]:
        raise ValueError("Study dataset fingerprint mismatch")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    images = load(args.dataset, "cpu", args.data, meta["validation_size"], download=False)[2][: args.images]
    if "cuda" in args.backend and len(images) < max(args.batches):
        raise ValueError("Provide at least one full batch of images")
    report = {
        "schema_version": 1,
        "complete": False,
        "meta": {
            "study_sha256": digest(args.study),
            "study_source": meta["source_sha256"],
            "benchmark_sha256": digest(__file__),
            "inference_sha256": digest(Path(__file__).with_name("inference.py")),
            "dataset": args.dataset,
            "seed": args.seed,
            "evaluation": meta["evaluation"],
            "hidden_dims": meta["hidden_dims"],
            "sparsity": fractions,
            "images": len(images),
            "input_features": meta.get("input_features", 784),
            "input_boundary": "full image, including column selection when pruned",
            "warmup": args.warmup,
            "samples": args.samples,
            "blocks": args.blocks,
            "batches": args.batches,
            "backend": args.backend,
            "graphs": args.graphs,
            "native": args.native,
            "native_optimized": args.native_optimized,
            "torch_threads": torch.get_num_threads(),
            "native_fallback": "batch-one PyTorch at close cutoffs" if args.native else None,
            "triton": triton.__version__ if args.triton else None,
            "direct": args.direct,
            "parity": "Identical predictions and logits within atol=1e-5, rtol=1e-4. "
            "Unfolded triton_model additionally requires zero maximum absolute error.",
            "kernel_sha256": digest(Path(__file__).with_name("spark_kernels.py")) if args.triton else None,
            "cuda": torch.version.cuda,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "cpu": platform.machine(),
            "gpu": torch.cuda.get_device_name() if "cuda" in args.backend else None,
            "precision": "float32",
            "transfer": "pinned host input to host logits for CUDA wall time",
            "cuda_coverage": "All requested images checked. Only full nonoverlapping batches are timed.",
        },
        "cases": [],
    }
    if args.native:
        from sparsity_lab.native import provenance

        report["meta"]["native_build"] = provenance()
    if args.guarded:
        from sparsity_lab.spark_kernels import GUARD_GAP

        report["meta"]["cuda_guard"] = {
            "gap": GUARD_GAP,
            "fallback": "Full batch via triton_model after one eager host check",
            "unit": "batches",
            "event_interval": "Includes the host decision. Compare synchronized wall time.",
            "memory_probe": "Last verification batch, including overlapping inputs for a partial tail",
            "matmul_precision": torch.get_float32_matmul_precision(),
        }
    with threadpool_limits(limits=1, user_api="blas"):
        report["meta"]["blas_threads"] = [
            lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"
        ]
        if any(n != 1 for n in report["meta"]["blas_threads"]):
            raise RuntimeError("Could not restrict BLAS to one thread")
        for fraction in fractions:
            row = rows[fraction]
            for backend in args.backend:
                model = restore(args.study, row, backend)
                for batch in [1] if backend == "cpu" else args.batches:
                    result = (
                        cpu_benchmark(model, images, args.dataset, args)
                        if backend == "cpu"
                        else cuda_benchmark(model, images, batch, args)
                    )
                    result.update(sparsity=fraction, weights_sha256=row["weights_sha256"])
                    result["block_order"] = [
                        block_order(list(result["timings"]), i) for i in range(args.blocks)
                    ]
                    result["excluded"] = [k for k, v in result["checks"].items() if not v["passed"]]
                    if result["excluded"]:
                        print("Parity gate failed:", result["excluded"], flush=True)
                    report["cases"].append(result)
                    save_json(args.out, report)
                    print(
                        f"{fraction} {backend} batch={batch}",
                        {k: round(v["wall"]["median_us"], 2) for k, v in result["timings"].items()},
                        flush=True,
                    )
                del model
    report["complete"] = True
    save_json(args.out, report)
    return report


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
