import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
import pytest
import torch

from sparsity_lab.experiment import ExperimentConfig, ResearchNet
from sparsity_lab.native import load_predictor
from sparsity_lab.records import case_id, digest, save_json
from sparsity_lab.study import DATASETS

pytest.importorskip("sparsity_lab_native")


def checkpoint(tmp_path, dataset="mnist", keep=1.0, columns=None, *, tie=False, bad=False):
    key = case_id(dataset, keep, 0)
    cfg = ExperimentConfig(
        model_name=key,
        seed=0,
        input_dim=784 if columns is None else len(columns),
        hidden_dims=[8],
        sparsity=keep,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(2026)
        model = ResearchNet(cfg).eval()
        if tie:
            model.network[0].weight.fill_(0.125)
            model.network[0].bias.fill_(1)
        else:
            bn = model.network[1]
            bn.running_mean.normal_()
            bn.running_var.uniform_(0.4, 1.5)
            bn.weight.uniform_(0.7, 1.2)
            bn.bias.normal_()
        if bad:
            model.network[0].bias[0] = float("nan")
    path = tmp_path / "sample.json"
    weights = tmp_path / "sample.json.weights" / (key + ".pt")
    weights.parent.mkdir()
    torch.save({"config": asdict(cfg), "state": model.state_dict(), "columns": columns}, weights)
    meta = {"checkpoints": True, "hidden_dims": [8], "input_features": cfg.input_dim}
    row = {
        "dataset": dataset,
        "seed": 0,
        "sparsity": keep,
        "columns": columns,
        "weights_sha256": digest(weights),
    }
    save_json(path, {"schema_version": 3, "meta": meta, "runs": [row]})
    return path, model


@pytest.mark.parametrize(
    "dataset,keep,columns",
    [
        ("mnist", 1.0, None),
        ("fashion", 0.5, [0, 30, 120, 583, 783]),
    ],
)
def test_predict_raw_pixels(tmp_path, dataset, keep, columns):
    path, model = checkpoint(tmp_path, dataset, keep, columns)
    state = torch.get_rng_state()
    predict = load_predictor(str(path), dataset=dataset, keep=keep)
    assert torch.equal(state, torch.get_rng_state())
    rng = np.random.default_rng(3)
    inputs = rng.integers(256, size=(13, 28, 28), dtype=np.uint8)
    inputs[0] = 0
    inputs[1] = 255
    _, mean, std = DATASETS[dataset]
    for image in inputs.transpose(0, 2, 1):
        x = ((torch.from_numpy(image).float() / 255 - mean) / std).reshape(1, -1)
        if columns is not None:
            x = x[:, columns]
        with torch.no_grad():
            expected = model(x)[0].numpy()
        actual = predict(image)
        assert actual.shape == (10,) and actual.dtype == np.float32
        assert actual.argmax() == expected.argmax()
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    assert predict.fallbacks < len(inputs)
    prior = actual.copy()
    other = predict(inputs[0])
    assert not np.shares_memory(actual, other)
    other.fill(0)
    np.testing.assert_array_equal(actual, prior)


def test_predict_tie_and_input_errors(tmp_path):
    path, model = checkpoint(tmp_path, keep=0.5, columns=[0, 4, 125], tie=True)
    predict = load_predictor(path, dataset="mnist", keep=0.5)
    pixels = np.zeros((28, 28), dtype=np.uint8)
    for invalid in (pixels[0], pixels.reshape(-1), pixels.astype("f"), pixels[None]):
        with pytest.raises(ValueError, match="uint8"):
            predict(invalid)
    assert predict.fallbacks == 0
    pixels.flat[4] = 222
    _, mean, std = DATASETS["mnist"]
    with torch.no_grad():
        expected = model((torch.tensor([[0.0, 222.0, 0.0]]) / 255 - mean) / std)[0].numpy()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(predict, [pixels] * 12):
            np.testing.assert_array_equal(result, expected)
    assert predict.fallbacks == 12
    first, second = predict(pixels), predict(pixels)
    assert not np.shares_memory(first, second)
    first.fill(0)
    np.testing.assert_array_equal(second, expected)


@pytest.mark.parametrize("columns", [[0, 0], [1, 0], [-1], [784], [True]])
def test_invalid_columns(tmp_path, columns):
    path, _ = checkpoint(tmp_path, columns=columns)
    with pytest.raises(ValueError, match="columns"):
        load_predictor(path, dataset="mnist")


def test_invalid_study(tmp_path):
    path, _ = checkpoint(tmp_path)
    for dataset, kwargs in [
        ("other", {}),
        ("mnist", {"keep": 0}),
        ("mnist", {"seed": True}),
        ("mnist", {"seed": 1}),
        ("fashion", {}),
    ]:
        with pytest.raises(ValueError):
            load_predictor(path, dataset=dataset, **kwargs)
    doc = json.loads(path.read_text())
    for change, error in [
        ({"schema_version": 2}, "v3"),
        ({"meta": {"checkpoints": False}}, "v3"),
        ({"runs": [{}]}, "records"),
        ({"runs": [{**doc["runs"][0], "columns": [0]}]}, "column mismatch"),
        ({"runs": doc["runs"] * 2}, "exactly one"),
        ({"meta": {**doc["meta"], "hidden_dims": [10]}}, "architecture"),
        ({"runs": [{**doc["runs"][0], "weights_sha256": "bad"}]}, "checksum"),
    ]:
        save_json(path, {**doc, **change})
        with pytest.raises(ValueError, match=error):
            load_predictor(path, dataset="mnist")
    save_json(path, {**doc, "runs": [{**doc["runs"][0], "seed": 2}]})
    with pytest.raises(FileNotFoundError):
        load_predictor(path, dataset="mnist", seed=2)


def test_nonfinite_weights(tmp_path):
    path, _ = checkpoint(tmp_path, bad=True)
    with pytest.raises(ValueError, match="non-finite"):
        load_predictor(path, dataset="mnist")


def test_bad_predictor_excluded_before_timing(tmp_path, monkeypatch):
    from sparsity_lab import native
    from sparsity_lab.predict_check import check_case

    path, _ = checkpoint(tmp_path)
    row = json.loads(path.read_text())["runs"][0]
    row["evaluation_samples"] = 3
    monkeypatch.setattr(native, "load_predictor", lambda *args, **kw: lambda x: np.ones(10))
    with pytest.raises(ValueError, match="parity failure"):
        check_case(path, row, np.zeros((3, 28, 28), dtype=np.uint8), torch.zeros(3, 784), np.zeros(3))


def test_warmup_and_timing_counters():
    from sparsity_lab.predict_check import time_predictors

    class Counter:
        def __init__(self):
            self.calls = []
            self.fallbacks = 3

        def __call__(self, x):
            self.calls.append(x)
            self.fallbacks += 1

    predictors = {name: Counter() for name in ("0", "1", "2")}
    values = time_predictors(predictors, list(range(9)), blocks=3, warmup=2)
    for name, predictor in predictors.items():
        assert predictor.calls == [0, 1, *range(9)]
        assert values[name]["timed_fallbacks"] == 9
        assert len(values[name]["wall"]["block_medians_us"]) == 3
