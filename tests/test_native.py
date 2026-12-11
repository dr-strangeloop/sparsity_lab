import numpy as np
import pytest

from sparsity_lab.native import native_methods, provenance
from sparsity_lab.study import numpy_inference

native = pytest.importorskip("sparsity_lab_native")


def test_build_identity():
    info = provenance()
    assert len(info["source_sha256"]) == 64
    assert info["noop_ns"] > 0


def test_installed_native_stale_build(monkeypatch, tmp_path):
    from sparsity_lab import native as adapter

    monkeypatch.setattr(adapter, "__file__", str(tmp_path / "native.py"))
    source = tmp_path / "_native_source" / "inference.cpp"
    source.parent.mkdir()
    source.write_text("different build")
    with pytest.raises(ValueError, match="build mismatch"):
        adapter.provenance()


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


@pytest.mark.parametrize("width", [1, 3, 4, 7, 10, 31, 256, 513])
@pytest.mark.parametrize("fraction", [0.3, 1.0])
def test_optimized_native_bitwise(width, fraction):
    rng = np.random.default_rng(203)
    layers = [
        (rng.normal(size=(b, a)).astype("f") / 18, rng.normal(size=b).astype("f") / 30)
        for a, b in [(37, width), (width, 17), (17, 10)]
    ]
    offset = -0.42
    methods = native_methods(layers, fraction, offset, optimized=True)
    samples = rng.normal(size=(42, 37)).astype("f")
    samples[0].fill(offset)
    samples[1].fill(-0.0)
    samples[2:12, ::2] = offset
    for x in samples:
        for name in ("native_dense", "native_both"):
            a, b = methods[name].network, methods[name + "_opt"].network
            assert a(x).tobytes() == b(x).tobytes()
            assert a.ambiguous == b.ambiguous


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("inputs", [False, True])
def test_mixed_fast_path(hidden, inputs):
    params = [(np.eye(7, dtype="f"), np.zeros(7, dtype="f"))] * 3
    old, new = [native.Network(params, [7, 2], hidden, inputs, -0.5, opt) for opt in (False, True)]
    x = np.array([-0.0, -0.5, 3, 3, 3, -5, 2], dtype="f")
    assert old(x).tobytes() == new(x).tobytes()
    assert old.ambiguous and new.ambiguous
    np.testing.assert_array_equal(new(x), [0, 0, 3, 3, 0, 0, 0])
    assert not new(np.zeros(7, dtype="f")).any()
    assert not new.ambiguous
