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
        ("MNIST · CUDA top 30%, fused selector", "gpu", "mnist", 0.3),
    ],
)
def test_published_latency(label, backend, dataset, keep):
    prefix = "optimized-reference" if backend == "cpu" else "gpu"
    report = read(f"bench-{prefix}-{dataset}.json")
    assert report["complete"] and report["meta"]["study_sha256"] == digest(SPARK / "reference.json")
    (row,) = [r for r in report["cases"] if r["sparsity"] == keep and r["batch"] == 1]
    methods = ("native_dense_opt", "native_both_opt") if backend == "cpu" else ("model", "triton")
    a, b = (row["timings"][k]["wall"]["median_us"] for k in methods)
    baseline, candidate, speedup = table_numbers(label)
    tolerance = 0.005001 if backend == "cpu" else 0.050001
    assert [baseline, candidate] == pytest.approx([a, b], abs=tolerance)
    assert speedup == pytest.approx(a / b, abs=0.005001)
    assert all(row["timings"][k]["min_agreement"] == 1 for k in methods)


def test_documentation_links():
    for path in (ROOT / "README.md", ROOT / "docs/reproduce.md", *SPARK.rglob("README.md")):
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


def test_reference_reports_retain_rejected_checks_and_graph_memory():
    graphs = []
    for ds in ("mnist", "fashion"):
        for backend in ("cpu", "gpu"):
            for case in read(f"bench-{backend}-{ds}.json")["cases"]:
                failed = case["failed_checks"]
                for seed, names in case["excluded_by_seed"].items():
                    assert set(names) == set(failed.get(seed, {}))
                    assert all(not check["passed"] for check in failed.get(seed, {}).values())
                graphs.extend(t for name, t in case["timings"].items() if name.endswith("_graph"))
    assert len(graphs) == 248
    assert all(t["max_persistent_bytes"] >= 0 for t in graphs)


def test_confirmed_shortlist_and_shapes():
    screen = read("replication.json")
    followup = read("confirmation.json")
    assert len(screen["settings"]) == 26
    assert len(followup["settings"]) == 5
    assert screen["protocol"]["evaluation"] == "validation"
    assert followup["protocol"]["evaluation"] == "test"
    assert not set(screen["protocol"]["seed_ids"]) & set(followup["protocol"]["seed_ids"])

    def identity(row):
        return row["features"], tuple(row["hidden_dims"]), row["keep"]

    passing = [r for r in screen["settings"] if r["within_mean_margin"]]
    assert len(passing) == 19
    low = min(passing, key=lambda r: sum(v["modeled_macs"] for v in r["datasets"].values()))
    high = max(screen["settings"], key=lambda r: sum(v["accuracy_pct"] for v in r["datasets"].values()))
    base_shape = (784, (256, 256, 128))
    sparse = min((r for r in passing if identity(r)[:2] == base_shape), key=lambda r: r["keep"])
    selected = {identity(r) for r in (low, high, sparse)}
    selected.update({(f, dims, 1.0) for f, dims, _ in selected})
    observed = {identity(r): r for r in followup["settings"]}
    assert selected == observed.keys()
    assert observed[identity(low)]["within_mean_margin"]
    for setting in (low, high):
        for data in observed[identity(setting)]["datasets"].values():
            assert f"{data['accuracy_pct']:.3f}%" in (ROOT / "README.md").read_text()


def test_training_mask_claim():
    pairs = [
        pair
        for width in (256, 512, 1024)
        for group in read(f"training-mask-{width}.json")["groups"]
        for pair in group["pairs"]
    ]
    assert len(pairs) == 48
    assert all(p["same_checkpoint_bytes"] and p["same_curve"] and p["same_activity"] for p in pairs)
    assert all(p["speedup"] > 1 and p["candidate_peak_bytes"] <= p["baseline_peak_bytes"] for p in pairs)


def test_compact_memory_sweep():
    from sparsity_lab.explorer import read_document

    rows = []
    for width in (256, 512, 1024):
        for ds in ("mnist", "fashion"):
            path = SPARK / "compact-memory" / f"bench-lean-val-784-{width}-{ds}.json"
            kind, doc = read_document(path.read_bytes())
            assert kind == "benchmark" and doc["complete"]
            meta = doc["meta"]
            assert meta["dataset"] == ds and meta["hidden_dims"] == [width, width, width // 2]
            assert meta["evaluation"] == "validation" and meta["seed_ids"] == [0, 1, 2]
            assert (meta["images"], meta["warmup"], meta["blocks"], meta["samples"]) == (5000, 30, 10, 100)
            assert len(doc["cases"]) == 12
            for r in doc["cases"]:
                if r["sparsity"] == 1:
                    continue
                ref = r["timings"]["triton_model"]
                assert ref["max_abs_error"] == 0 and ref["examples_per_seed"] == [5000] * 3
                if width == 1024 and ds == "mnist" and r["batch"] == 128 and r["sparsity"] == 0.1:
                    fused = r["timings"]["triton_compact_bn"]
                    assert fused["vs_fused_dense"]["wins_by_seed"] == [10] * 3
                    assert fused["vs_compact"]["wins_by_seed"] == [10] * 3
                    assert [round(t["wall"]["median_us"]) for t in (ref, fused)] == [904, 344]
                    assert [t["max_extra_forward_bytes"] / 1024 for t in (ref, fused)] == [1032, 614]
                rows.append(r)
    assert len(rows) == 48
    for name, eligible, eager, replay, smaller in [
        ("triton_compact", 43, 14, 8, 0),
        ("triton_compact_bn", 39, 37, 19, 39),
    ]:
        for suffix, passes in [("", eager), ("_graph", replay)]:
            group = [r["timings"][name + suffix] for r in rows if name + suffix in r["timings"]]
            assert len(group) == eligible
            assert sum(t["vs_fused_dense"]["passes_latency_gate"] for t in group) == passes
        assert (
            sum(
                r["timings"][name]["max_extra_forward_bytes"]
                < r["timings"]["triton_model"]["max_extra_forward_bytes"]
                for r in rows
                if name in r["timings"]
            )
            == smaller
        )
    failures = [
        checks["triton_compact_bn"]
        for r in rows
        for checks in r["failed_checks"].values()
        if "triton_compact_bn" in checks
    ]
    assert len(failures) == 12 and all(f["prediction_mismatches"] == 0 for f in failures)
    assert all(r["sparsity"] == 0.3 for r in rows if "triton_compact_bn" in r["excluded"])


def test_precision_and_optimized_cpu_gates():
    cells = [r for study in read("precision.json")["studies"] for r in study["cells"]]
    assert len(cells) == 72 and all(row["within_mean_margin"] for row in cells)
    assert sum(row["latency_screen"] for row in cells) == 51
    assert not any(row["latency_screen"] for row in cells if row["batch"] == 1)
    assert sum(row["changed_predictions"] > 0 for row in cells) == 68
    cpu = [
        c["timings"]["native_both_opt"]
        for ds in ("mnist", "fashion")
        for c in read(f"bench-optimized-reference-{ds}.json")["cases"]
    ]
    assert len(cpu) == 12 and all(t["vs_optimized_dense"]["passes_latency_gate"] for t in cpu)
    assert sum(t["vs_unoptimized"]["passes_latency_gate"] for t in cpu) == 11


def test_normalized_cpu_finalists():
    confirmation = read("confirmation.json")
    seeds = confirmation["protocol"]["seed_ids"]
    assert seeds == [11, 12, 13, 14, 15]
    for ds in ("mnist", "fashion"):
        candidates = {}
        for shape in ("784-256", "640-256", "784-1024"):
            doc = read(f"final-cpu/bench-final-cpu-confirm-{shape}-{ds}.json")
            meta = doc["meta"]
            assert meta["seed_ids"] == seeds and meta["dataset"] == ds and meta["evaluation"] == "test"
            assert meta["study_sha256"] == confirmation["input_sha256"][f"confirm-{shape}.json"]
            assert (meta["images"], meta["warmup"], meta["blocks"], meta["samples"]) == (10000, 100, 20, 500)
            for c in doc["cases"]:
                skip = c["timings"]["native_both_opt"]
                assert skip["examples_per_seed"] == [10000] * 5 and skip["min_agreement"] == 1
                assert skip["vs_optimized_dense"]["passes_latency_gate"]
                candidates[(shape, c["sparsity"])] = skip["wall"]
        assert len(candidates) == 5
        baseline = candidates.pop(("784-256", 1))
        for other in candidates.values():
            assert all(
                a < b for a, b in zip(baseline["seed_medians_us"], other["seed_medians_us"], strict=True)
            )
        compact = candidates["640-256", 0.4]
        assert round(100 * (compact["median_us"] / baseline["median_us"] - 1)) == (
            63 if ds == "mnist" else 46
        )


def test_raw_api_uses_the_same_held_out_checkpoints():
    from sparsity_lab.explorer import prediction_rows, read_document
    from sparsity_lab.report import paired_evidence

    kind, doc = read_document((SPARK / "confirmation.json").read_bytes())
    assert kind == "comparison" and doc["raw_cpu"]["threads"] == 1
    assert doc["raw_cpu"]["affinity"] == [19]
    assert doc["raw_cpu"]["blocks"] == 20 and doc["raw_cpu"]["warmup"] == 100
    assert doc["raw_cpu"]["compare_lookup"]
    samples = fallbacks = 0
    for ds in ("mnist", "fashion"):
        assert len(prediction_rows(doc, ds)) == 5
        for setting in doc["settings"]:
            stem = Path(setting["study"]).stem
            source = read(f"final-cpu/bench-final-cpu-{stem}-{ds}.json")
            case = next(c for c in source["cases"] if c["sparsity"] == setting["keep"])
            records = setting["datasets"][ds]["raw_cpu"]
            passed = paired_evidence(records, "vs_indexed_lookup", 20)["passes_latency_gate"]
            assert passed == (setting["hidden_dims"][0] == 256)
            assert [r["weights_sha256"] for r in records] == case["weights_sha256"]
            timed = case["timings"]["native_both_opt"]["timed_fallbacks"]
            assert [r["timed_fallbacks"] for r in records] == timed
            for r in records:
                assert r["check"]["examples"] == 10000 and r["check"]["max_abs_error"] < 6.5e-6
                assert r["correct"] == round(r["study_accuracy"] * 10000)
                assert (
                    r["identical_logits"] and r["indexed_lookup"]["timed_fallbacks"] == r["timed_fallbacks"]
                )
                samples += r["check"]["examples"]
                fallbacks += r["timed_fallbacks"]
    assert (samples, fallbacks) == (500000, 2164)


def test_cutoff_guard_tradeoff():
    entries = []
    for width in (512, 1024):
        for ds in ("mnist", "fashion"):
            doc = read(f"cutoff-guard/bench-guarded-val-784-{width}-{ds}.json")
            meta = doc["meta"]
            assert meta["cuda_guard"]["gap"] == 5e-5 and meta["cuda_guard"]["unit"] == "batches"
            assert meta["seed_ids"] == [0, 1, 2] and meta["blocks"] == 12 and meta["samples"] == 100
            assert not meta["graphs"] and meta["evaluation"] == "validation"
            for c in doc["cases"]:
                assert c["sparsity"] == 0.3
                guard = c["timings"]["triton_compact_bn_guarded"]
                assert guard["examples_per_seed"] == [5000] * 3 and guard["min_agreement"] == 1
                assert not guard["vs_fused_dense"]["passes_latency_gate"]
                assert [len(ids) for ids in guard["fallback_batch_indices"]] == guard["reference_fallbacks"]
                assert ("vs_unguarded" in guard) == ("triton_compact_bn" in c["timings"])
                entries.append((guard, c["excluded"]))
    assert len(entries) == 16
    assert sum("triton_compact_bn" in excluded for _, excluded in entries) == 9
    assert sum(sum(item["timed_fallbacks"]) for item, _ in entries) == 41996


def test_installed_wheel_reproduction():
    from sparsity_lab.records import case_id

    confirmation = read("confirmation.json")
    evidence = read("wheel-reproduction.json")
    assert evidence["same_comparison_settings_and_scores"] and evidence["cases"] == 50
    assert len(evidence["studies"]) == 3
    expected = {
        (setting["study"], case_id(ds, setting["keep"], row["seed"])): row
        for setting in confirmation["settings"]
        for ds, score in setting["datasets"].items()
        for row in score["raw_cpu"]
    }
    for study in evidence["studies"]:
        name = study["study"]
        assert study["original_study_sha256"] == confirmation["input_sha256"][name]
        assert study["repeat_study_sha256"] != study["original_study_sha256"]
        for pair in study["checks"]:
            row = expected.pop((name, pair["case"]))
            assert pair["original_weights_sha256"] == pair["repeat_weights_sha256"] == row["weights_sha256"]
            assert pair["original_final_accuracy"] == pair["repeat_final_accuracy"] == row["study_accuracy"]
            assert set(pair["identical"]) == set(evidence["matched"]) and all(pair["identical"].values())
    assert not expected and set(evidence["matched"].values()) == {50}


def test_input_density_probe():
    from statistics import median

    from sparsity_lab.report import paired_evidence

    doc = read("input-density.json")
    confirmation = read("confirmation.json")
    assert doc["study_sha256"] == confirmation["input_sha256"]["confirm-784-256.json"]
    assert doc["protocol"] == {"blocks": 10, "samples": 100, "warmup": 50}
    assert len(doc["groups"]) == 22
    for ds, last in [("mnist", 627), ("fashion", 549)]:
        rows = [r for r in doc["groups"] if r["dataset"] == ds]
        assert [r["nonzero_pixels"] for r in rows] == [round(784 * i / 10) for i in range(11)]
        for group in rows:
            assert [row["seed"] for row in group["validation"]] == doc["seeds"]
            assert [row["seed"] for row in group["timings"]] == doc["seeds"]
            for item in group["validation"]:
                for method in ("both", "hidden"):
                    check = item["checks"][method]
                    assert check["examples"] == 1000 and check["passed"] and check["agreement"] == 1
            for method in ("both", "hidden"):
                assert group["median_us"][method] == median(r[method]["median_us"] for r in group["timings"])
            gate = paired_evidence(group["timings"], "vs_hidden", 10)
            assert group["gate"] == gate and gate["passes_latency_gate"] == (group["nonzero_pixels"] <= last)
        assert rows[-1]["median_us"]["both"] > rows[-1]["median_us"]["hidden"]
