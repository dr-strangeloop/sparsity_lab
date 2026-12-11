import numpy as np
import pytest

from sparsity_lab.native import native_methods, provenance
from sparsity_lab.study import numpy_inference

native = pytest.importorskip("sparsity_lab_native")


def test_build_identity():
    info = provenance()
    assert len(info["source_sha256"]) == 64
    assert info["noop_ns"] > 0


@pytest.mark.parametrize("fraction", [0.01, 0.3, 1.0])
def test_direct_accumulation(fraction):
    rng = np.random.default_rng(33)
    layers = [
        (rng.normal(size=(b, a)).astype("f") / 12, rng.normal(size=b).astype("f") / 12)
        for a, b in [(37, 15), (15, 8), (8, 3)]
    ]
    methods = native_methods(layers, fraction, -0.5)
    reference = numpy_inference(layers, fraction, False)
    for x in [np.full(37, -0.5, "f"), np.zeros(37, "f"), rng.normal(size=37).astype("f")]:
        values = {k: fn(x) for k, fn in methods.items()}
        np.testing.assert_allclose(values["native_dense"], values["native_hidden"], atol=1e-6)
        np.testing.assert_allclose(values["native_input"], values["native_both"], atol=1e-6)
        for key, y in values.items():
            np.testing.assert_allclose(y, reference(x), atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(y, methods[key](x))


def test_ties_and_bad_shapes():
    layers = [(np.eye(4, dtype="f"), np.zeros(4, dtype="f"))] * 2
    for fn in native_methods(layers, 0.5, 0).values():
        np.testing.assert_array_equal(fn(np.ones(4, "f")), [1, 1, 0, 0])
        assert fn.fallbacks == 1
        np.testing.assert_array_equal(fn.network(np.ones(4, "f")), [1, 1, 0, 0])
        with pytest.raises(ValueError):
            fn(np.zeros(5, "f"))
    for counts in ([], [0], [9]):
        with pytest.raises(ValueError):
            native.Network(layers, counts, True, True, 0.0)
