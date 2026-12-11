"""Sparsity Lab's measured-results dashboard. Launch with streamlit run sparsity_app.py."""

import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import plotly.graph_objects as go
import streamlit as st

from sparsity_lab.explorer import (
    DATASET_LABELS,
    ROOT,
    benchmark_rows,
    csv_text,
    label,
    read_document,
    study_rows,
    training_args,
)

INK, TEAL, GOLD = "#4B6CD5", "#09877D", "#CE792D"
PALETTE = [INK, TEAL, GOLD, "#9160CE", "#CA4C60", "#6D8292"]


def chart(fig, height=330):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=12, b=12),
        legend=dict(orientation="h", y=-0.23),
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def export(doc, rows, title):
    st.divider()
    a, b, c = st.columns(3)
    a.download_button(
        "Full results · JSON", json.dumps(doc, indent=2, allow_nan=False), "sparsity.json", "application/json"
    )
    if rows:
        b.download_button("Selected table · CSV", csv_text(rows), "comparison.csv", "text/csv")
        text = title + "\n\n" + "\n".join("  |  ".join(f"{k} = {v}" for k, v in r.items()) for r in rows)
        c.download_button("Summary · TXT", text, "summary.txt", "text/plain")


def display_study(doc):
    meta = doc["meta"]
    ds = st.sidebar.selectbox("Dataset", list(doc["summary"]), format_func=DATASET_LABELS.get)
    stats = doc["summary"][ds]
    levels = sorted(stats, key=float, reverse=True)
    key = st.sidebar.selectbox(
        "Highlight", levels, index=levels.index("0.3") if "0.3" in levels else 0, format_func=label
    )
    chosen = stats[key]
    features = meta.get("input_features", 784)
    dims = " → ".join(map(str, [features, *meta["hidden_dims"], 10]))
    split = meta.get("evaluation", "test")
    device = meta.get("gpu") or str(meta.get("device", "unspecified")).upper()
    title = f"{DATASET_LABELS[ds]} · {split} split · {device} · {dims}"
    st.header("Accuracy and activity")
    st.caption(title)
    if not doc.get("complete", True):
        st.warning(
            f"Partial study · {len(doc.get('missing', []))} cases outstanding. Only completed cases appear."
        )
    delta = chosen["delta_pp"]
    a, b, c = st.columns(3)
    a.metric(
        f"{label(key)} accuracy",
        f"{100 * chosen['acc_mean']:.2f}%",
        None if delta is None or key == "1.0" else f"{delta:+.2f} pp vs ReLU",
    )
    b.metric("Modeled MACs / dense", f"{100 * chosen['effective_mac_fraction']:.1f}%")
    c.metric("Independent seeds", chosen["seeds"])
    st.caption(
        "MACs estimate work if zero activations can be skipped. The first layer reads all retained inputs. "
        "Timing and energy cannot be inferred from this percentage."
    )
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Learning curves")
        fig = go.Figure()
        for i, f in enumerate(levels):
            curve = stats[f]["curve_mean"]
            fig.add_scatter(
                x=list(range(1, len(curve) + 1)),
                y=[v * 100 for v in curve],
                name=label(f),
                mode="lines+markers" if len(curve) == 1 else "lines",
                line=dict(color=PALETTE[i % len(PALETTE)], width=3.5 if f == key else 1.6),
            )
        fig.update_xaxes(title="Epoch")
        fig.update_yaxes(title=f"Mean {split} accuracy (%)")
        chart(fig)
    with right:
        st.subheader("Positive activations")
        fig = go.Figure()
        for f, color in [(key, TEAL)] + ([("1.0", INK)] if key != "1.0" and "1.0" in stats else []):
            vals = stats[f]["layer_active_mean"]
            fig.add_bar(
                x=[f"Layer {i + 1}" for i in range(len(vals))],
                y=[v * 100 for v in vals],
                name=label(f),
                marker_color=color,
            )
        fig.update_yaxes(title="Neurons firing (%)", rangemode="tozero")
        chart(fig)
    rows = study_rows(doc, ds)
    st.subheader("All settings")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "SD is the sample standard deviation in percentage points. Paired changes use matching ReLU seeds. "
        "CPU timings are per image at batch 1, aggregated by median over timed seeds. Blank cells lack data."
    )
    with st.expander("Study configuration"):
        st.json(meta)
    export(doc, rows, title)


def display_benchmark(doc):
    meta = doc["meta"]
    st.header("Inference latency")
    backend = st.sidebar.selectbox("Backend", sorted({c["backend"] for c in doc["cases"]}))
    subset = [c for c in doc["cases"] if c["backend"] == backend]
    batch = st.sidebar.selectbox("Batch size", sorted({c["batch"] for c in subset}))
    seeds = meta.get("seed_ids", [meta.get("seed", "?")])
    seed_label = "Seeds " + ", ".join(map(str, seeds))
    title = f"{DATASET_LABELS[meta['dataset']]} · {backend.upper()} · batch {batch} · {seed_label}"
    st.caption(title)
    if "aggregation" in meta:
        st.caption(meta["aggregation"])
    if meta.get("native"):
        st.info(
            "Native paths are guarded. Near a top-k tie they recompute the image with PyTorch. "
            "This cost is included in the timing. The JSON records fallback counts."
        )
    if not doc.get("complete", True):
        st.warning("Partial timing run. Some cases are missing.")
    for case in subset:
        if case["batch"] == batch and case.get("excluded"):
            st.warning(f"{label(case['sparsity'])} failed parity checks for {', '.join(case['excluded'])}.")
    rows = benchmark_rows(doc, backend, batch)
    if rows:
        chosen = st.selectbox("Activation", list(dict.fromkeys(r["Activation"] for r in rows)))
        selected = sorted((r for r in rows if r["Activation"] == chosen), key=lambda r: r["Median (µs)"])
        fig = go.Figure()
        for metric, color in [("Median (µs)", TEAL), ("p95 (µs)", INK)]:
            fig.add_bar(
                name=metric,
                x=[r["Path"] for r in selected],
                y=[r[metric] for r in selected],
                marker_color=color,
            )
        fig.update_yaxes(title="Wall time per batch (µs)")
        chart(fig, 390)
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.warning("No eligible timings for this batch.")
    st.caption(
        "CUDA wall time includes input and output transfers. CUDA events span device work and dispatch gaps. "
        "Legacy methods can retain extra ties. Graph setup is excluded from steady-state timing."
    )
    with st.expander("Benchmark configuration"):
        st.json(meta)
    export(doc, rows, title)


def display_legacy(doc):
    st.header("Archived MNIST experiment")
    st.info("Single-seed v1 results. Historical energy and FLOP estimates are preserved in the JSON only.")
    fig = go.Figure()
    rows = []
    for name, data in doc.items():
        series = "ReLU" if name == "standard" else f"Top {name[7:-3]}%"
        fig.add_scatter(x=[r["epoch"] for r in data], y=[r["val_acc"] * 100 for r in data], name=series)
        rows.append({"Activation": series, "Epochs": len(data), "Accuracy (%)": data[-1]["val_acc"] * 100})
    fig.update_xaxes(title="Epoch")
    fig.update_yaxes(title="Test accuracy (%)")
    chart(fig)
    st.dataframe(rows, hide_index=True, width="stretch")
    export(doc, rows, "Archived v1 · MNIST")


def calculator():
    st.header("What can zero skipping save?")
    st.info("Hypothetical MAC calculation. No measured accuracy, time or energy is implied.")
    width = st.select_slider("First two layer widths", [128, 256, 512, 1024], value=256)
    active = st.slider("Assumed positive hidden activations (%)", 0, 100, 30)
    features = st.slider("Retained input features", 1, 784, 784)
    first = features * width
    later = width**2 + width * (width // 2) + (width // 2) * 10
    modeled = first + later * active / 100
    a, b, c = st.columns(3)
    a.metric("Dense MACs", f"{first + later:,}")
    b.metric("Modeled MACs", f"{modeled:,.0f}")
    c.metric("First-layer floor", f"{100 * first / (first + later):.1f}%")
    fig = go.Figure()
    fig.add_bar(
        name="Input layer", y=["Dense", "Skip zeros"], x=[first, first], orientation="h", marker_color=INK
    )
    fig.add_bar(
        name="Remaining layers",
        y=["Dense", "Skip zeros"],
        x=[later, modeled - first],
        orientation="h",
        marker_color=TEAL,
    )
    fig.update_layout(barmode="stack", xaxis_title="MACs per image")
    chart(fig, 260)


def train():
    st.header("Run a paired study")
    st.caption("Train ReLU and one top-k model with the same seeds. A new directory preserves each run.")
    with st.form("train"):
        a, b, c = st.columns(3)
        settings = {
            "dataset": a.selectbox("Training dataset", list(DATASET_LABELS), format_func=DATASET_LABELS.get),
            "device": b.selectbox("Device", ["auto", "cuda", "cpu", "mps"]),
            "keep": c.slider("Keep (%)", 1, 99, 30),
            "epochs": a.number_input("Epochs", 1, 200, 20),
            "seeds": b.number_input("Seed count", 1, 10, 3),
            "seed": c.number_input("First seed", 0, 99999, 0),
            "widths": [
                int(v)
                for v in a.selectbox("Hidden widths", ["256 256 128", "512 512 256", "1024 1024 512"]).split()
            ],
            "batch": b.selectbox("Batch size", [32, 64, 128, 256, 512], index=2),
            "features": c.number_input("Input features", 1, 784, 784),
            "lr": a.selectbox("Learning rate", [0.0001, 0.0005, 0.001, 0.005], index=2),
            "dropout": b.slider("Dropout", 0.0, 0.8, 0.2),
            "holdout": c.selectbox("Validation images (0 uses test)", [5000, 0]),
        }
        submitted = st.form_submit_button("Start training", type="primary")
    if submitted:
        run_dir = Path(os.environ.get("SPARSITY_RUNS_DIR", "runs")).expanduser().resolve()
        out = run_dir / uuid4().hex / "study.json"
        st.session_state["latest_path"] = str(out)
        st.session_state.pop("trained", None)
        cmd = [sys.executable, "-m", "sparsity_lab.study", *training_args(settings, out)]
        env = os.environ.copy()
        if not Path(__file__).with_name("examples").is_dir():
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, [str(Path(__file__).resolve().parent.parent), env.get("PYTHONPATH")])
            )
        with st.spinner("Training paired models…"):
            completed = subprocess.run(cmd, text=True, capture_output=True, env=env)
            if not completed.returncode and out.is_file():
                st.session_state["trained"] = str(out)
        if completed.returncode or not out.is_file():
            st.error(f"Training did not complete. Check {out} for completed cases.")
            st.code((completed.stderr or completed.stdout or "Missing output file")[-2500:])
            return
    if st.session_state.get("latest_path") and not st.session_state.get("trained"):
        latest = Path(st.session_state["latest_path"])
        st.caption(f"Most recent run · {latest}")
        if latest.is_file() and st.button("Load completed cases"):
            display_study(read_document(latest.read_bytes())[1])
    if st.session_state.get("trained"):
        path = Path(st.session_state["trained"])
        st.caption(f"Last successful run · {path}")
        display_study(read_document(path.read_bytes())[1])


def main():
    st.set_page_config(page_title="Sparsity Lab", layout="wide")
    st.sidebar.title("Sparsity Lab")
    mode = st.sidebar.radio("Workspace", ["Results", "Open JSON", "MAC calculator", "Train"])
    try:
        if mode == "MAC calculator":
            calculator()
            return
        if mode == "Train":
            train()
            return
        if mode == "Open JSON":
            upload = st.sidebar.file_uploader("Study, benchmark or archive", type="json")
            if upload is None:
                st.info("Choose a study, benchmark or v1 JSON file in the sidebar.")
                return
            raw = upload.getvalue()
        else:
            spark = ROOT / "results" / "spark"
            files = {}
            if (spark / "reference.json").is_file():
                files["DGX Spark · study"] = spark / "reference.json"
            files["Apple Silicon · study"] = ROOT / "results" / "study.json"
            for path in sorted(spark.glob("bench-*.json")):
                files["DGX Spark · " + path.stem.replace("-", " ")] = path
            files["MNIST · v1 archive"] = ROOT / "experiment_results.json"
            raw = files[st.sidebar.selectbox("Results file", list(files))].read_bytes()
        kind, doc = read_document(raw)
        {"study": display_study, "benchmark": display_benchmark, "legacy": display_legacy}[kind](doc)
    except (OSError, ValueError) as error:
        st.error(f"Unable to display results. {error}")


if __name__ == "__main__":
    main()
