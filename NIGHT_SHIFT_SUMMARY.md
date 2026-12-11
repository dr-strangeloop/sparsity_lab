# Sparsity Lab · night shift

**In progress.** Approved window Dec 10, 10:35 p.m. to Dec 11, 6:35 a.m. Pacific. Branch `night-shift/sparsity-max`, based on `f158fe6`. All builds, tests, training and timings run on DGX Spark GB10. The existing GPU service remains untouched.

## Verified checkpoints

| Commit | Evidence |
|---|---|
| `7de3719` | Original four-case CUDA smoke completed in 17.78 s. Both datasets passed checksums. |
| `0c73e2d` | Exact positive top-k, lower indices win ties. All four smoke accuracies reproduced. |
| `5607923` | Resumable studies with dataset and weight hashes. Passed interruption and mismatch checks. |
| `17756ce` | Matched CPU and CUDA harness with parity gates and four batch sizes. |
| `b5b19d4` | Triton selection matched stable PyTorch exactly at widths 3–4096, FP32, FP16 and BF16. |
| `e87e644` | Training-set column selection and CUDA graph training. Fused Adam parity checked with dropout disabled. Dropout varied across replays and repeated with the same seed. |
| `fd3c236` | Results-first dashboard, historical archive, calculator and real training. Two live training cases verified. |
| `193851d` | Source distribution and wheel built on Spark. Fresh environment ran both CLIs and opened the bundled studies. |
| `0591bcf`, `0cb5ba0` | Original and corrected reference grids, 36 of 36 cells each. |
| `f7ef9a4`, `85fc23c` | Optional native CPU extension and per-stage CUDA profiles. |
| `e2d2ba9`, `5ce0746` | Per-method parity rejection, paired seed reports and 180 measured CPU/GPU cases. Seven bundled views verified. |
| `da599da` | Unfolded exact Triton selection and compact indexed CUDA path. 140 tests. |
| `1174d94` | Paired study comparisons with data and protocol checks. 144 tests. |
| `1e3c0c5` | 126-case holdout screen at seven input/width combinations. |
| `a8114cf` | BF16 accuracy and latency harness, including partial evaluation batches. |
| `f179a8c` | Fused training mask. Every learned tensor and curve matched the reference across four two-epoch cases. |
| `2b31deb` | Interactive architecture comparison with shared or same-shape controls. Eight installed views and 174 tests passed. |

## Measurements

The original Spark control took 50 min 7 s, overlapping development checks. The [corrected reference](results/spark/reference.json) reproduced ReLU at 98.70% MNIST and 90.39% Fashion-MNIST. Top 30% changed from 98.69% and 90.30% to 98.70% and 90.24%. Use separate matched runs for speed comparisons.

| Metric | Matched baseline | Candidate |
|---|---:|---:|
| MNIST CPU, ReLU, batch 1 | Native dense 40.30 µs | Skip input and hidden zeros 20.05 µs |
| Fashion-MNIST CPU, ReLU, batch 1 | Native dense 41.94 µs | Skip input and hidden zeros 30.10 µs |
| MNIST CUDA, top 30%, batch 1 | Stable PyTorch 495.2 µs | Folded Triton 208.5 µs |

The optimized CUDA ReLU baseline was faster at 134.5 µs. See [protocols, exclusions and detailed tables](results/spark/README.md). No energy measurements were made.

## Blocked / Needs Review

- Pip flags the NVIDIA cuSPARSELt wheel's internal SBSA tag. The binary is aarch64 and actual CUDA training passed. No structured sparse acceleration is assumed.
- Folding changed a top-k cutoff on two GPU cases. Failed candidates are excluded. Native top-k handles close cutoffs by falling back to PyTorch inside the timed call.
- Three queued commands shared a shell variable that was missing from their environment. They exited before running benchmarks. The corrected queue exports the workspace path and writes new logs.
- Raw jobs, environment logs, weights and their manifests live in the dedicated Spark workspace under `~/dev/sparsity-night-20261210/`. Only compact, verified evidence is committed.
