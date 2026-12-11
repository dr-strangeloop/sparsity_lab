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

## Measurements

The [original full Spark control](results/spark/control-full.json) completed all 36 cases in 50 min 7 s. ReLU averaged 98.70% MNIST and 90.39% Fashion-MNIST. Top 30% averaged 98.69% and 90.30%. Control training overlapped development checks, so its elapsed time is for provenance only. Apples-to-apples inference measurements are pending.

## Blocked / Needs Review

- Pip flags the NVIDIA cuSPARSELt wheel's internal SBSA tag. The binary is aarch64 and actual CUDA training passed. No structured sparse acceleration is assumed.
- Raw jobs, environment logs, weights and their manifests live in the dedicated Spark workspace under `~/dev/sparsity-night-20261210/`. Only compact, verified evidence is committed.
