"""Adapter for the optional native CPU extension, built separately from the Python wheel."""

import hashlib
import json
import time
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from sparsity_lab.experiment import keep_count
from sparsity_lab.study import DATASETS, fold, numpy_inference


class GuardedForward:
    """Re-evaluate close cutoffs in the reference reduction order, inside the timed call."""

    def __init__(self, network, reference):
        self.network = network
        self.reference = reference
        self.fallbacks = 0

    def __call__(self, x):
        output = self.network(x)
        if self.network.ambiguous:
            self.fallbacks += 1
            return self.reference(x)
        return output


def _verified_extension():
    try:
        import sparsity_lab_native as ext
    except ImportError as exc:
        raise ValueError("Install the native extension with python -m pip install ./native") from exc
    package = Path(__file__).resolve().parent
    src = package / "_native_source" / "inference.cpp"
    if not src.is_file():
        src = package.parent / "native" / "inference.cpp"
    if not src.is_file():
        raise ValueError("Missing native source for build verification. Reinstall Sparsity Lab")
    if hashlib.sha256(src.read_bytes()).hexdigest() != ext.source_sha256:
        raise ValueError(
            "Native build mismatch. Install the Python package and ./native from the same revision"
        )
    return ext


def provenance():
    ext = _verified_extension()
    noop = ext.noop
    start = time.perf_counter_ns()
    for _ in range(10000):
        noop()
    return {
        "source_sha256": ext.source_sha256,
        "compiler": ext.compiler,
        "kernel_flags": ext.kernel_flags,
        "module": Path(ext.__file__).name,
        "noop_ns": (time.perf_counter_ns() - start) / 10000,
    }


def _parameters(layers, fraction):
    params = [(np.ascontiguousarray(w.T), bias) for w, bias in layers]
    counts = [keep_count(w.shape[0], fraction) for w, _ in layers[:-1]]
    return params, counts


def native_methods(layers, fraction, background, *, optimized=False):
    try:
        from sparsity_lab_native import Network
    except ImportError as exc:
        raise ValueError("Run python -m pip install ./native or omit --native") from exc

    params, counts = _parameters(layers, fraction)
    reference = numpy_inference(layers, fraction, False)
    variants = {
        "native_dense": Network(params, counts, False, False, background),
        "native_hidden": Network(params, counts, True, False, background),
        "native_input": Network(params, counts, False, True, background),
        "native_both": Network(params, counts, True, True, background),
    }
    if optimized:
        variants["native_dense_opt"] = Network(params, counts, False, False, background, True)
        variants["native_both_opt"] = Network(params, counts, True, True, background, True)
    return {name: GuardedForward(net, reference) for name, net in variants.items()}


class NativePredictor:
    """Single-image CPU inference. Construct with load_predictor."""

    def __init__(self, forward, table, columns):
        self._forward = forward
        self._table = table
        self._columns = None if columns is None else np.asarray(columns, dtype=np.intp)
        self._lock = Lock()

    @property
    def fallbacks(self):
        """Count calls re-evaluated by PyTorch near a top-k cutoff."""
        return self._forward.fallbacks

    def __call__(self, pixels):
        """Map a raw 28×28 uint8 image to ten independent float32 logits."""
        pixels = np.asarray(pixels)
        if pixels.dtype != np.uint8 or pixels.shape != (28, 28):
            raise ValueError("Expected one 28×28 uint8 image")
        values = pixels.reshape(-1)
        if self._columns is not None:
            values = values[self._columns]
        # Both the full image and a column selection are flat uint8 indices.
        normalized = self._table.take(values)
        # The native network owns mutable scratch buffers and a cutoff flag.
        # Its return array and the PyTorch fallback output each own fresh storage.
        with self._lock:
            logits = self._forward(normalized)
        if not np.isfinite(logits).all():
            raise FloatingPointError("Non-finite prediction")
        return logits


def load_predictor(study_path, *, dataset, seed=0, keep=1.0):
    """Load a trusted v3 study. Missing study or weight files raise FileNotFoundError."""
    from sparsity_lab.benchmark import restore

    if dataset not in DATASETS or type(seed) is not int or seed < 0:
        raise ValueError("Expected a known dataset and nonnegative integer seed")
    keep_count(1, keep)
    ext = _verified_extension()
    path = Path(study_path)
    doc = json.loads(path.read_text())
    meta = doc.get("meta") if isinstance(doc, dict) else None
    if not isinstance(meta, dict) or doc.get("schema_version") != 3 or meta.get("checkpoints") is not True:
        raise ValueError("Expected a v3 study saved with --checkpoints")
    if not isinstance(doc.get("runs"), list) or any(
        not isinstance(row, dict) or not {"dataset", "seed", "sparsity", "weights_sha256"} <= row.keys()
        for row in doc["runs"]
    ):
        raise ValueError("Invalid study checkpoint records")
    matches = [r for r in doc["runs"] if (r["dataset"], r["seed"], r["sparsity"]) == (dataset, seed, keep)]
    if len(matches) != 1:
        raise ValueError("Expected exactly one checkpoint for the requested dataset, seed and keep fraction")
    row = matches[0]
    with torch.random.fork_rng(devices=[]):
        model = restore(path, row, "cpu")
    cfg = model.config
    columns = model.columns
    if (
        cfg.hidden_dims != meta.get("hidden_dims")
        or cfg.input_dim != meta.get("input_features", 784)
        or cfg.output_dim != 10
    ):
        raise ValueError("Checkpoint architecture disagrees with the study")
    if columns is None:
        if cfg.input_dim != 784:
            raise ValueError("Missing checkpoint columns")
    elif (
        not isinstance(columns, list)
        or any(type(i) is not int or not 0 <= i < 784 for i in columns)
        or columns != sorted(set(columns))
    ):
        raise ValueError("Invalid checkpoint columns")

    _, mean, std = DATASETS[dataset]
    table = ((torch.arange(256, dtype=torch.float32) / 255.0 - mean) / std).numpy()
    params, counts = _parameters(fold(model), keep)
    if not all(np.isfinite(a).all() for layer in params for a in layer):
        raise ValueError("Checkpoint contains non-finite folded weights")
    network = ext.Network(params, counts, True, True, float(table[0]), True)

    @torch.inference_mode()
    def reference(x):
        return model(torch.from_numpy(x).unsqueeze(0))[0].numpy()

    return NativePredictor(GuardedForward(network, reference), table, columns)
