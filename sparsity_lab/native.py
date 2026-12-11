"""Adapter for the optional native CPU extension, built separately from the Python wheel."""

import hashlib
import time
from pathlib import Path

import numpy as np

from sparsity_lab.experiment import keep_count
from sparsity_lab.study import numpy_inference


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


def provenance():
    try:
        import sparsity_lab_native as ext
    except ImportError as exc:
        raise ValueError("Run python -m pip install ./native or omit --native") from exc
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


def native_methods(layers, fraction, background, *, optimized=False):
    try:
        from sparsity_lab_native import Network
    except ImportError as exc:
        raise ValueError("Run python -m pip install ./native or omit --native") from exc

    params = [(np.ascontiguousarray(w.T), bias) for w, bias in layers]
    counts = [keep_count(w.shape[0], fraction) for w, _ in layers[:-1]]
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
