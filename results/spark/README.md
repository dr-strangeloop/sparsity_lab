# DGX Spark measurements

## Original implementation

`control.json` comes from the unmodified `f158fe6` study on a GB10 (compute capability 12.1, driver 580.82.09, Ubuntu 24.04 aarch64, Python 3.12.3). From the directory containing the verified datasets under `data/`, with the baseline checkout in `baseline/`, run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python baseline/study.py \
  --epochs 1 --seeds 1 --sparsity 1.0 0.1 --datasets mnist fashion --out runs/control.json
```

The four-case smoke run took 17.78 seconds including interpreter startup and CPU timing. Training ran on CUDA. The latency fields in this file are **CPU** microseconds per image, batch 1. This run checks reproducibility and does not estimate converged accuracy. GPU resources were shared. All eight training and test archives passed torchvision's checksums, with 60,000 training and 10,000 test examples per dataset.

The package inventory is in [spark-freeze.txt](../../environments/spark-freeze.txt). The CUDA 13 wheel index supplied Torch and torchvision. Pip reports a platform warning for the cuSPARSELt 0.8.1 wheel because its internal tag says `manylinux2014_sbsa` while its filename says `manylinux2014_aarch64`. The shared library is ARM aarch64. CUDA forward, backward and actual training passed. This does not verify structured sparse kernel support.

## Exact selection checks

On two repeats using the corrected stable sort, all four one-epoch study accuracies matched the original. Per-layer activity and modeled MACs matched between repeats. In the separate legacy `experiment.py` path, reinitializing at the same seed for each setting kept one-epoch MNIST ReLU at 96.68% and moved top 10% from 94.91% to 95.01%. The old comparison initialized its second model from a different RNG state. The v1 configuration and CLI still accept zero as a ReLU alias. New study fractions must be in (0, 1]. Only finite activation inputs are supported.

## Full control

The unmodified study at `f158fe6` wrote [control-full.json](control-full.json) using `python baseline/study.py --out runs/control-full.json` with the same thread environment. All 36 cases completed in 3,006.73 seconds on a shared Spark. Other smoke checks overlapped this run. Use it to compare final accuracy, activity and modeled MACs. For speed comparisons, use the separate matched benchmark with identical weights, input ordering, thread affinity and timing boundaries.

## Corrected reference

[reference.json](reference.json) contains the corrected 36-case study at `5607923`. The GB10 trained each case for 20 epochs on all 60,000 training examples. Evaluation on the 10,000 test examples each epoch follows the original protocol. The final epoch is always reported. Architecture selection uses a separate training holdout.

```sh
taskset -c 19 python study-verified/study.py --device cuda --offline --checkpoints --out runs/reference.json --resume
```

The Spark's CPU core 19 was selected from the high-frequency cores. The interpreter ran with OMP, OpenBLAS and MKL thread counts set to 1. The data and code fingerprints in the file identify the exact run. Newer revisions can produce a fresh result with the same settings. Resume requires the original source fingerprint and saved weights.

| Keep | MNIST accuracy ± SD | Fashion-MNIST accuracy ± SD | MNIST modeled MACs | Fashion modeled MACs |
|---|---:|---:|---:|---:|
| ReLU | 98.700 ± 0.010% | 90.390 ± 0.079% | 78.64% | 79.85% |
| 50% | 98.670 ± 0.030% | 90.310 ± 0.036% | 78.69% | 79.71% |
| 30% | 98.700 ± 0.108% | 90.240 ± 0.205% | 76.49% | 76.57% |
| 20% | 98.623 ± 0.046% | 89.987 ± 0.108% | 73.42% | 73.44% |
| 10% | 98.257 ± 0.078% | 89.153 ± 0.186% | 70.07% | 70.07% |
| 5% | 97.710 ± 0.115% | 88.030 ± 0.203% | 68.39% | 68.39% |

Means and sample standard deviations use seeds 0, 1 and 2. At 30% the paired mean change from ReLU was 0.00 percentage points on MNIST and −0.15 on Fashion-MNIST. Three seeds give limited precision. The MAC percentages assume hidden-activation skipping relative to a fully dense network with the same widths. ReLU already produces many zeros.
