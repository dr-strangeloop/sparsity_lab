"""Check and time raw-image prediction on every test image of matched studies."""

import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from sparsity_lab import native
from sparsity_lab.benchmark import comparison, parity, restore, run_blocks
from sparsity_lab.compare import compare, read_cases
from sparsity_lab.records import digest, save_json
from sparsity_lab.study import DATASETS, dataset, dataset_hashes


class _IndexedLookup(native.NativePredictor):
    """Original f5462ea input lookup and output copy, retained only as a timing control."""

    def __call__(self, pixels):
        pixels = np.asarray(pixels)
        if pixels.dtype != np.uint8 or pixels.shape != (28, 28):
            raise ValueError("Expected one 28×28 uint8 image")
        values = pixels.reshape(-1)
        if self._columns is not None:
            values = values[self._columns]
        normalized = self._table[values]
        with self._lock:
            logits = self._forward(normalized).copy()
        if not np.isfinite(logits).all():
            raise FloatingPointError("Non-finite prediction")
        return logits


@torch.inference_mode()
def check_case(path, row, images, normalized, labels, *, control=None):
    if row["evaluation_samples"] != len(images):
        raise ValueError("Wrong test split size")
    model = restore(path, row, "cpu")
    predict = native.load_predictor(path, dataset=row["dataset"], seed=row["seed"], keep=row["sparsity"])
    inputs = normalized if model.columns is None else normalized[:, model.columns]
    expected = torch.cat([model(x[None]) for x in inputs]).numpy()
    actual = np.stack([predict(pixels) for pixels in images])
    if control is not None:
        previous = np.stack([control(pixels) for pixels in images])
        if previous.tobytes() != actual.tobytes() or predict.fallbacks != control.fallbacks:
            raise ValueError("Lookup changed logits or fallback counts")
    check = parity(expected, actual)
    if not check["passed"]:
        raise ValueError(f"Raw predictor parity failure for {model.config.model_name}: {check}")
    correct = int((actual.argmax(1) == labels).sum())
    # Single-image and batched reductions can round differently near a decision boundary.
    if abs(correct - row["final_acc"] * len(images)) > 1 + 1e-8:
        raise ValueError(f"Test accuracy differs by more than one image for {model.config.model_name}")
    return predict, {
        "seed": row["seed"],
        "weights_sha256": row["weights_sha256"],
        "correct": correct,
        "study_accuracy": row["final_acc"],
        "check": check,
    }


def time_predictors(predictors, images, blocks, warmup):
    """Rotate all settings on the same images. Each test image is timed exactly once per setting."""
    args = argparse.Namespace(blocks=blocks, samples=len(images) // blocks, warmup=warmup)
    before = {}

    def sample(name, i):
        x, predict = images[i % len(images)], predictors[name]
        start = time.perf_counter_ns()
        predict(x)
        return (time.perf_counter_ns() - start) / 1000, None

    def counters():
        before.update({name: fn.fallbacks for name, fn in predictors.items()})

    times, _ = run_blocks(list(predictors), sample, args, 1, False, after_warmup=counters)
    return {
        name: {"wall": times[name]["wall"], "timed_fallbacks": predict.fallbacks - before[name]}
        for name, predict in predictors.items()
    }


def measure(baseline, alternatives, data, blocks=20, warmup=100, *, compare_lookup=False):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _measure(baseline, alternatives, data, blocks, warmup, compare_lookup)
    finally:
        torch.set_num_threads(threads)


def _measure(baseline, alternatives, data, blocks, warmup, compare_lookup):
    result = compare(baseline, alternatives)
    protocol = result["protocol"]
    if protocol["evaluation"] != "test" or protocol["validation_size"] != 0:
        raise ValueError("Only final test studies can be timed with this command")
    if blocks < 1 or warmup < 0:
        raise ValueError("Expected positive blocks and nonnegative warmup")
    paths = {p.name: p for p in [baseline, *alternatives]}
    cases = {}
    for name, path in paths.items():
        (meta, rows, _), sha = read_cases(path)
        if not meta["checkpoints"] or sha != result["input_sha256"][name]:
            raise ValueError(f"Missing checkpoints or changed study in {name}")
        cases[name] = rows
    args = argparse.Namespace(datasets=protocol["datasets"], data=data, offline=True, validation_size=0)
    if dataset_hashes(args) != protocol["dataset_sha256"]:
        raise ValueError("Dataset fingerprint mismatch")

    with threadpool_limits(limits=1):
        result["raw_cpu"] = {
            "method": "load_predictor",
            "compare_lookup": compare_lookup,
            "warmup": warmup,
            "blocks": blocks,
            "arch": platform.machine(),
            "load_average": [],
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "threads": torch.get_num_threads(),
            "libraries": [
                {k: r[k] for k in ("internal_api", "version", "num_threads")} for r in threadpool_info()
            ],
            "native_build": native.provenance(),
            "source_sha256": {
                name: digest(Path(__file__).with_name(name))
                for name in ("predict_check.py", "native.py", "benchmark.py", "study.py")
            },
        }
        for ds in protocol["datasets"]:
            split = dataset(ds, data, False, False)
            images, labels = split.data.numpy(), split.targets.numpy()
            if not len(images) or len(images) % blocks or len(labels) != len(images):
                raise ValueError("Blocks must divide the full labeled test split evenly")
            _, mean, std = DATASETS[ds]
            normalized = ((split.data.float() / 255 - mean) / std).flatten(1)
            for seed in protocol["seed_ids"]:
                predictors, checks = {}, {}
                for i, setting in enumerate(result["settings"]):
                    name = setting["study"]
                    row = cases[name][ds, setting["keep"], seed]
                    control = None
                    if compare_lookup:
                        base = native.load_predictor(paths[name], dataset=ds, seed=seed, keep=setting["keep"])
                        control = _IndexedLookup(base._forward, base._table, base._columns)
                        predictors[f"control-{i}"] = control
                    predictors[str(i)], checks[str(i)] = check_case(
                        paths[name], row, images, normalized, labels, control=control
                    )
                load = {"dataset": ds, "seed": seed}
                if hasattr(os, "getloadavg"):
                    load["before"] = os.getloadavg()
                timings = time_predictors(predictors, images, blocks, warmup)
                if hasattr(os, "getloadavg"):
                    load["after"] = os.getloadavg()
                result["raw_cpu"]["load_average"].append(load)
                for i, setting in enumerate(result["settings"]):
                    score = setting["datasets"][ds]
                    if compare_lookup:
                        old = timings[f"control-{i}"]
                        new = timings[str(i)]
                        if new["timed_fallbacks"] != old["timed_fallbacks"]:
                            raise ValueError("Lookup changed timed fallbacks")
                        new["indexed_lookup"] = old
                        new["vs_indexed_lookup"] = comparison(old["wall"], new["wall"])
                        new["identical_logits"] = True
                    score.setdefault("raw_cpu", []).append({**checks[str(i)], **timings[str(i)]})
                print(
                    f"{ds} seed={seed} verified and timed {len(predictors)} paths × {len(images)} images",
                    flush=True,
                )
    if any(digest(path) != result["input_sha256"][name] for name, path in paths.items()):
        raise ValueError("Study changed during measurement")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument(
        "--compare-lookup", action="store_true", help="Pair with the original NumPy lookup and copy"
    )
    parser.add_argument("studies", nargs="*", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    save_json(
        args.out,
        measure(
            args.baseline,
            args.studies,
            args.data,
            args.blocks,
            args.warmup,
            compare_lookup=args.compare_lookup,
        ),
    )


if __name__ == "__main__":
    main()
