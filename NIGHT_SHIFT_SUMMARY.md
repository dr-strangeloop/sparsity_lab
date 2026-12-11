# Sparsity Lab · night shift

**In progress** · Dec 10, 10:35 p.m. to Dec 11, 6:35 a.m. Pacific · `night-shift/sparsity-max` from `f158fe6`. Builds, tests, training and measurements ran on DGX Spark GB10 via Tailscale. The existing GPU service stayed running.

**For batch-one CPU inference, start with ReLU and skip black pixels and inactive neurons.** It avoids paying for top-k selection. For accuracy, the wider ReLU led on both test sets. For fewer modeled operations, the 640-pixel top-40% network met the 0.2-point mean accuracy target on both.

## Measured changes

| Same-model comparison | Baseline | Candidate | Speedup |
|---|---:|---:|---:|
| MNIST CPU ReLU, optimized native dense → skip zeros | 35.95 µs | 12.27 µs | 2.93× |
| Fashion-MNIST CPU ReLU, same paths | 36.34 µs | 20.58 µs | 1.77× |
| MNIST CPU top 30%, same paths | 47.70 µs | 23.22 µs | 2.05× |
| MNIST CUDA top 30%, stable PyTorch → folded Triton | 495.2 µs | 208.5 µs | 2.38× |
| MNIST top 30%, 20 epochs of training and validation, Adam → fused Adam with CUDA graphs | 20.66 s | 7.10 s | 2.91× |

Inference rows are median batch-one wall times over three seeds. CPU starts with normalized pixels on one pinned thread. CUDA includes host transfers. Folded CUDA ReLU was faster at 134.5 µs. Graph training used about 64 MiB more memory. Replacing the stable training sort with a Triton mask then gave 1.13–1.35× group speedups with byte-identical checkpoints in all 48 pairs. No energy measurements were made.

[Five fresh test seeds](results/spark/confirmation.json) gave **98.702% MNIST and 90.258% Fashion-MNIST** at 640 pixels and 40% kept, versus 98.646% and 90.346% for full-input ReLU. This saves about 16% in the hidden-zero MAC model. The Fashion-MNIST difference of −0.088 points is smaller than its paired SD of 0.272 points. Width-1024 ReLU reached 98.910% and 91.020% at roughly 5.7–5.9× the modeled work.

## Verified milestones

| Commits | Outcome |
|---|---|
| `7de3719`, `0c73e2d`, `5607923` | Original control, stable positive top-k and resumable, checksum-verified studies. All four smoke scores reproduced. |
| `0591bcf`, `0cb5ba0` | Both 36-case Spark grids completed. Reference top-30% accuracy changed from 98.69/90.30% to 98.70/90.24%. |
| `17756ce`, `b5b19d4`, `85fc23c`, `e2d2ba9`, `5ce0746` | Matched profiling and parity checks, 180 inference cases and paired seed reports. |
| `da599da`, `251b3e4`, `322d0f4`, `26e81db` | 48 profiles, 360 CUDA cases and lower-memory compact kernels. A width-1024 gather at batch 512 took 4,792 µs against 250 µs for the dense projection. |
| `e87e644`, `f179a8c`, `1ce5f12`, `4fb44bb`, `f34be75` | Graph training, fused masks, timing comparisons and checkpoint identity checks. |
| `1174d94`, `1e3c0c5`, `3e23d84`, `f17d008` | 126 holdout runs, 416 follow-ups, a frozen shortlist and 50 final test runs. |
| `a8114cf`, `f5ad6e9` | BF16 passed 51/72 timing screens. It changed some predictions in 68 groups. |
| `f7ef9a4`, `8221db9`, `c03456c`, `069bbfc` | Native CPU baselines, 90 architecture cases and optimized comparison on 360,000 timed images per method. |
| `fd3c236`, `193851d`, `2b31deb`, `8dd0a3b`, `ad1503a` | Explorer, packaging, matched controls, reproduction guide, native build verification and loopback-only default. |
| `0fe0936`, `94b6d07` | Single-image native API, end-to-end timing and an accuracy/latency explorer. Raw image smoke tests matched PyTorch on 2,570 predictions. |

## Blocked / Needs Review

- No item has reached the three-attempt parking rule. Three queued jobs initially exited before measurement because a workspace variable was missing. Exporting it fixed the queue and the runs completed.
- Changed reduction order can move a top-k cutoff. Reports exclude any candidate that fails numerical or class parity on a seed. Native inference rechecks close cutoffs in PyTorch inside the timed call. The guard is heuristic.
- Pip warns about the cuSPARSELt 0.8.1 SBSA platform tag on aarch64. CUDA training and inference worked. Structured sparse acceleration remains unverified. The Spark was shared, so repeat close timings on an idle machine before deployment.

## Review next

Start with the [measurement notes](results/spark/README.md) and [reproduction guide](docs/reproduce.md). Use the validation comparisons for model selection. Repeat the raw-image checks on representative inputs before generalizing from these two datasets. Keep the training interface private.

The dedicated Spark workspace is `~/dev/sparsity-night-20261210/`. Raw runs, weights, logs, public data and build artifacts are mirrored under the ignored local `runs/spark/` directory. The branch carries portable evidence. No changes were pushed to `main`.
