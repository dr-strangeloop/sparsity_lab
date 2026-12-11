"""Keep the published headline numbers and bundled evidence in sync."""

import json
import re
from pathlib import Path

import pytest

from sparsity_lab.records import digest, summarize

ROOT = Path(__file__).resolve().parents[1]
SPARK = ROOT / "results" / "spark"


def read(name):
    return json.loads((SPARK / name).read_text())


def table_numbers(label):
    prefix = f"| {label} |"
    lines = [line for line in (ROOT / "README.md").read_text().splitlines() if line.startswith(prefix)]
    assert len(lines) == 1
    return [
        float(field.strip().rstrip("%×")) for field in lines[0].removeprefix(prefix).strip("|").split("|")
    ]


def test_published_accuracy_and_work():
    study = read("reference.json")
    assert study["complete"] and not study["missing"] and len(study["runs"]) == 36
    summary = summarize(study["runs"])
    for fraction in (1.0, 0.3, 0.1, 0.05):
        label = "ReLU" if fraction == 1 else f"Top {fraction:.0%}"
        mnist, fashion = (summary[ds][str(fraction)] for ds in ("mnist", "fashion"))
        expected = [mnist["acc_mean"], fashion["acc_mean"], mnist["effective_mac_fraction"]]
        assert table_numbers(label) == pytest.approx([100 * v for v in expected], abs=0.005001)


@pytest.mark.parametrize(
    "label,backend,dataset,keep",
    [
        ("MNIST · native CPU ReLU", "cpu", "mnist", 1.0),
        ("Fashion-MNIST · native CPU ReLU", "cpu", "fashion", 1.0),
        ("MNIST · native CPU top 30%", "cpu", "mnist", 0.3),
        ("MNIST · CUDA top 30%", "gpu", "mnist", 0.3),
    ],
)
def test_published_latency(label, backend, dataset, keep):
    report = read(f"bench-{backend}-{dataset}.json")
    assert report["complete"] and report["meta"]["study_sha256"] == digest(SPARK / "reference.json")
    (row,) = [r for r in report["cases"] if r["sparsity"] == keep and r["batch"] == 1]
    methods = ("native_dense", "native_both") if backend == "cpu" else ("model", "triton")
    a, b = (row["timings"][k]["wall"]["median_us"] for k in methods)
    baseline, candidate, speedup = table_numbers(label)
    tolerance = 0.005001 if backend == "cpu" else 0.050001
    assert [baseline, candidate] == pytest.approx([a, b], abs=tolerance)
    assert speedup == pytest.approx(a / b, abs=0.005001)
    assert all(row["timings"][k]["min_agreement"] == 1 for k in methods)


def test_documentation_links():
    for path in (ROOT / "README.md", ROOT / "docs/reproduce.md", SPARK / "README.md"):
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if not link.startswith(("https://", "http://", "#")):
                assert (path.parent / link.split("#")[0]).is_file(), (path, link)


def test_reported_native_context():
    fallbacks = 0
    for ds, expected, active in [("mnist", 47.26, 19.28), ("fashion", 46.93, 50.01)]:
        cases = read(f"bench-cpu-{ds}.json")["cases"]
        relu = next(case for case in cases if case["sparsity"] == 1)
        dense = relu["timings"]["dense"]["wall"]["median_us"]
        assert dense == pytest.approx(expected, abs=0.005001)
        assert 100 * relu["raw_pixel_active"] == pytest.approx(active, abs=0.005001)
        for case in cases:
            path = case["timings"]["native_both"]
            assert path["vs_native_dense"]["passes_latency_gate"]
            fallbacks += sum(path["timed_fallbacks"])
    assert fallbacks == 2458


def test_reported_cuda_exclusions_and_tail():
    mnist = read("bench-gpu-mnist.json")["cases"]
    fashion = read("bench-gpu-fashion.json")["cases"]
    sparse = [case for case in mnist + fashion if case["sparsity"] < 1]
    eligible = [case["timings"]["triton"] for case in sparse if "triton" in case["timings"]]
    assert len(sparse) == 40 and len(eligible) == 38
    assert all(row["vs_matched"]["passes_latency_gate"] for row in eligible)
    one = {case["sparsity"]: case["timings"] for case in mnist if case["batch"] == 1}
    assert one[1]["folded"]["wall"]["median_us"] == pytest.approx(134.5, abs=0.050001)
    graph = one[0.3]["triton_graph"]["wall"]
    assert graph["median_us"] == pytest.approx(116.1, abs=0.050001)
    assert graph["p95_us"] == pytest.approx(594.5, abs=0.050001)
