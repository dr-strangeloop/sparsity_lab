# Sparsity Lab · morning handoff

**Eight hours on DGX Spark GB10** · Dec 10, 2026, 10:35 p.m. to Dec 11, 6:35 a.m. Pacific. [Review the working branch](https://github.com/dr-strangeloop/sparsity_lab/compare/main...night-shift/sparsity-max). Base `f158fe6`, verified release `756c6d2`. No push or merge to `main`.

**Use the 784-pixel, width-256 ReLU with native zero skipping for single images.** It won on both datasets in all five fresh seeds. The 640-pixel top-40% model cut modeled multiply-accumulates by about 16% but ran 63% slower on MNIST and 46% slower on Fashion-MNIST with normalized inputs. No energy measurements were made.

## Spark measurements

| Matched comparison | Before | After |
|---|---:|---:|
| MNIST ReLU, optimized native dense → skip zeros | 35.95 µs | 12.27 µs (2.93×) |
| Fashion-MNIST ReLU, same paths | 36.34 µs | 20.58 µs (1.77×) |
| MNIST ReLU API, raw bytes, original → revised lookup | 21.44 µs | 17.94 µs |
| Fashion-MNIST ReLU API, same paths | 30.34 µs | 26.54 µs |
| MNIST CUDA top 30%, stable PyTorch → folded Triton | 495.2 µs | 208.5 µs |
| MNIST top 30%, 20 epochs, Adam → fused Adam and CUDA graphs | 20.66 s | 7.10 s |

Inference uses median batch-one wall time. Native CPU starts with normalized pixels on one pinned thread. The API includes preprocessing and validation. CUDA includes transfers. Folded CUDA ReLU took 134.5 µs. Graph training used about 64 MiB more memory.

[Final test accuracy](results/spark/confirmation.json) averaged **98.646% MNIST and 90.346% Fashion-MNIST** for baseline ReLU, **98.702% and 90.258%** for the lower-work model and **98.910% and 91.020%** for width-1024 ReLU. The wider model needed roughly 5.7–5.9× the modeled work.

## Verified milestones

| Commits | Outcome |
|---|---|
| `0c73e2d`, `5607923`, `0591bcf`, `0cb5ba0` | Stable top-k, resumable studies and two complete 36-case Spark grids. |
| `17756ce`, `b5b19d4`, `5ce0746`, `322d0f4` | Matched benchmarking, exact Triton selection and 360 CUDA crossover cases. |
| `e87e644`, `f179a8c`, `4fb44bb`, `f34be75` | Graph training and fused masks. All 48 mask pairs produced identical checkpoint bytes with 1.13–1.35× group speedups. |
| `1e3c0c5`, `3e23d84`, `f17d008`, `68609fb` | 126 holdout runs, 416 follow-ups and 50 frozen test cases. [Retraining from the installed wheel](results/spark/wheel-reproduction.json) reproduced all 50 checkpoints byte for byte. |
| `069bbfc`, `c1c2e31`, `6c80065` | CPU timing and [synthetic density checks](results/spark/README.md#when-does-input-skipping-help). Fully populated inputs were slightly slower with skipping. |
| `ad1503a`, `0fe0936`, `94b6d07`, `f70d402` | Loopback explorer and single-image API. All 500,000 paired outputs were byte-identical, with no class disagreements against PyTorch. |
| `a3ae97e`, `4e06f04`, `ad54e3e`, `756c6d2` | Compact CUDA kernels, fallback analysis and exact regeneration of all 22 benchmark reports. |

## Blocked / Needs Review

- No item hit the three-attempt limit. Three queued jobs exited before measurement because a workspace variable was missing. Exporting it fixed the queue and the runs completed.
- [Compact CUDA](results/spark/compact-memory/README.md) cut MNIST batch-128 time from 904 to 344 µs at width 1024 and 10% kept. Nine of 48 groups failed logit tolerance. The guard recovered all nine but reran 41,996 of 57,600 timed batches and won 0/16 speed comparisons. Prefer the unfolded selector for logit agreement. BF16 changed predictions in 68/72 groups.
- `pip check` flags the cuSPARSELt 0.8.1 SBSA tag on aarch64. The library loaded, and CUDA training and inference worked. Structured sparse acceleration remains unverified.

## Verification and next steps

**256 tests passed** in both the checkout and source distribution, with 86% package coverage in the checkout. Lint, formatting, all 12 installed explorer views and loopback HTTP checks passed. With CUDA hidden, 161 tests passed and 72 skipped.

The local `runs/spark/` mirror of `~/dev/sparsity-night-20261210/` passed all 2,066 checks in `SHA256SUMS-final`. All 816 checkpoints matched 56 completed study manifests. All 15 Spark worktrees were clean. Find the wheel and source archive in `artifacts/delivery/`, measurements in `artifacts/lookup-confirmation.json` and repeat runs in `runs/wheel-repeat/`.

Open **DGX Spark · confirmation** in `sparsity-explorer` to compare p95 latency with accuracy. Review the [timing boundaries](results/spark/README.md) and [reproduction commands](docs/reproduce.md). The Spark was shared. Repeat close comparisons on an idle system with representative images before deployment.
