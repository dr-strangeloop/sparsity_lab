import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from sparsity_lab.explorer import ROOT, csv_text, read_document, study_rows, training_args
from sparsity_lab.study import parser


def test_files_and_export():
    kind, doc = read_document((ROOT / "results/study.json").read_bytes())
    assert kind == "study"
    rows = study_rows(doc, "mnist")
    assert len(rows) == 6 and rows[0]["Accuracy (%)"] == 98.65
    assert rows[0]["Timed seeds"] == 1
    assert len(csv_text(rows).splitlines()) == 7
    assert read_document((ROOT / "experiment_results.json").read_bytes())[0] == "legacy"


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "{}",
        "null",
        '{"standard": []}',
        '{"meta":{}, "runs":[{}]}',
        '{"standard":[{"epoch":1,"val_acc":NaN}]}',
    ],
)
def test_reject_broken(raw):
    with pytest.raises(ValueError):
        read_document(raw)


def test_every_training_control_is_forwarded():
    args = parser().parse_args(
        training_args(
            dict(
                dataset="fashion",
                device="cuda",
                epochs=7,
                seeds=2,
                seed=23,
                keep=13,
                widths=[64, 32],
                batch=64,
                lr=0.0005,
                dropout=0.4,
                holdout=5000,
                features=512,
            ),
            "output.json",
        )
    )
    assert (args.datasets, args.device, args.epochs, args.seeds, args.seed_start) == (
        ["fashion"],
        "cuda",
        7,
        2,
        23,
    )
    assert (args.sparsity, args.hidden_dims, args.batch_size) == ([1.0, 0.13], [64, 32], 64)
    assert (args.lr, args.dropout, args.validation_size, args.input_features) == (0.0005, 0.4, 5000, 512)
    assert args.out == Path("output.json") and args.checkpoints


def make_app():
    return AppTest.from_file(str(ROOT / "sparsity_app.py"), default_timeout=20).run()


def test_navigation():
    app = make_app()
    assert not app.exception and not app.error
    assert app.sidebar.selectbox[0].value == "DGX Spark · study"
    app.sidebar.selectbox[0].select("DGX Spark · bench gpu mnist").run()
    assert app.header[0].value == "Inference latency" and not app.exception
    app.sidebar.selectbox[0].select("DGX Spark · bench cpu fashion").run()
    assert app.info and not app.exception
    app.sidebar.selectbox[0].select("Apple Silicon · study").run()
    assert app.metric[0].value == "98.66%"
    app.sidebar.selectbox[1].select("fashion").run()
    assert app.metric[0].value == "90.34%"
    app.sidebar.selectbox[0].select("MNIST · v1 archive").run()
    assert "Archived" in app.header[0].value
    app.radio[0].set_value("MAC calculator").run()
    assert app.metric[0].value == "300,288"
    app.radio[0].set_value("Open JSON").run()
    assert app.info and not app.exception


def test_training_failure_stays_visible(monkeypatch):
    app = make_app()
    app.radio[0].set_value("Train").run()
    monkeypatch.setattr(
        "subprocess.run", lambda *a, **kw: SimpleNamespace(returncode=1, stderr="Expected failure", stdout="")
    )
    app.button[0].click().run()
    assert app.error and "Expected failure" in app.code[0].value
    assert not app.metric and not app.exception


def test_benchmark_document():
    doc = {
        "meta": {"dataset": "mnist"},
        "cases": [
            {
                "batch": 1,
                "backend": "cpu",
                "sparsity": 0.3,
                "timings": {"dense": {"wall": {"median_us": 5, "p95_us": 6, "images_per_second": 200000}}},
            }
        ],
    }
    assert read_document(json.dumps(doc))[0] == "benchmark"
    doc["cases"][0]["timings"]["dense"]["device"] = None
    with pytest.raises(ValueError):
        read_document(json.dumps(doc))


def test_integer_baseline_and_boolean():
    doc = json.loads((ROOT / "results/study.json").read_text())
    doc["runs"][0]["sparsity"] = 1
    assert read_document(json.dumps(doc))[1]["summary"]["mnist"]["1.0"]["seeds"] == 3
    doc["runs"][0]["sparsity"] = True
    with pytest.raises(ValueError):
        read_document(json.dumps(doc))


def test_comparison_control_and_margin():
    from sparsity_lab.explorer import comparison_rows

    kind, doc = read_document((ROOT / "results/spark/validation.json").read_bytes())
    assert kind == "comparison"

    def target(rows):
        return next(
            r for r in rows if r["Hidden widths"] == "512 × 512 × 256" and r["Activation"] == "Top 10%"
        )

    rows = comparison_rows(doc, "fashion", 0.2)
    status = "Mean within margin on all datasets"
    assert len(rows) == 21 and sum(r[status] for r in rows) == 8
    assert target(rows)["Paired Δ (pp)"] == pytest.approx(-0.18)
    assert target(rows)[status]
    own = target(comparison_rows(doc, "fashion", 0.2, True))
    assert own["Paired Δ (pp)"] == pytest.approx(-0.5666666667)
    assert not own[status]
    assert not target(comparison_rows(doc, "mnist", 0.1))[status]
    assert len(csv_text(rows).splitlines()) == 22
    doc["settings"][0]["datasets"]["fashion"]["paired_deltas_pp"].pop()
    with pytest.raises(ValueError, match="paired"):
        read_document(json.dumps(doc))


def test_comparison_explorer():
    app = make_app()
    app.sidebar.selectbox[0].select("DGX Spark · validation").run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "8 / 21"
    assert app.dataframe[0].value.shape[0] == 21
    app.sidebar.checkbox[0].check().run()
    assert "matching" in app.caption[0].value
    app.sidebar.number_input[0].set_value(5.0).run()
    assert app.metric[0].value == "14 / 14"
    assert "ReLU" not in app.dataframe[0].value["Activation"].values
    app.sidebar.selectbox[1].select("mnist").run()
    assert not app.exception and not app.error
    app.sidebar.selectbox[0].select("DGX Spark · study").run()
    assert not app.exception and app.metric[0].value == "98.70%"


def test_prediction_chart_and_model_switch():
    doc = json.loads((ROOT / "results/spark/confirmation.json").read_text())
    doc["raw_cpu"] = {"method": "load_predictor", "blocks": 1, "arch": "test", "threads": 1}
    for i, row in enumerate(doc["settings"]):
        for ds, score in row["datasets"].items():
            ref = next(r for r in doc["settings"] if r["study"] == doc["baseline"] and r["keep"] == 1)
            base = ref["datasets"][ds]["accuracy_pct"]
            score["raw_cpu"] = [
                {
                    "seed": seed,
                    "study_accuracy": (base + delta) / 100,
                    "correct": round((base + delta) * 100),
                    "timed_fallbacks": 0,
                    "check": {
                        "examples": 10000,
                        "passed": True,
                        "agreement": 1,
                        "prediction_mismatches": 0,
                        "max_abs_error": 0,
                    },
                    "wall": {
                        "median_us": i + 1 if ds == "fashion" else 5 - i,
                        "p95_us": 20 - i,
                        "block_medians_us": [i + 1 if ds == "fashion" else 5 - i],
                        "block_p95_us": [20 - i],
                    },
                }
                for seed, delta in zip(doc["protocol"]["seed_ids"], score["paired_deltas_pp"], strict=True)
            ]
    app = AppTest.from_string(
        "import streamlit as st\nfrom sparsity_lab.dashboard import display_comparison\n"
        "display_comparison(st.session_state['report'])",
        default_timeout=30,
    )
    app.session_state["report"] = doc
    app.run()

    def colors():
        traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
        return {trace["name"]: trace["marker"]["color"] for trace in traces}

    palette = colors()
    assert not app.exception and app.header[0].value == "Single-image CPU inference"
    assert list(app.dataframe[0].value["Median (µs)"]) == [1, 2, 3, 4, 5]
    next(x for x in app.radio if x.label == "Latency per image").set_value("p95 (µs)").run()
    assert list(app.dataframe[0].value["p95 (µs)"]) == [16, 17, 18, 19, 20]
    assert colors() == palette
    app.sidebar.selectbox[0].select("mnist").run()
    assert colors() == palette
    assert not app.exception and app.dataframe[0].value["Seed SD (pp)"].notna().all()
    app.sidebar.radio[0].set_value("Modeled work").run()
    assert not app.exception and app.header[0].value == "Accuracy and modeled work"


@pytest.mark.parametrize("broken", [{"protocol": {}, "settings": []}, {"protocol": None, "settings": "bad"}])
def test_malformed_comparison(broken):
    with pytest.raises(ValueError):
        read_document(json.dumps(broken))
