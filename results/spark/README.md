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

## GPU latency

The [MNIST](bench-gpu-mnist.json) and [Fashion-MNIST](bench-gpu-fashion.json) reports cover 144 matched cases at `e2d2ba9`. Each case includes 30 warmups per path, then 13 blocks of 100 timed batches using a rotating Latin square. The input pool is the first 1,024 test images. These are repeated-input latency measurements. CUDA wall time includes pinned host input, transfers, execution and synchronization back to host logits. Events omit the copies but can include dispatch gaps. Graph setup has its own field.

| MNIST batch | ReLU PyTorch | ReLU folded | Top 30% PyTorch | Top 30% folded | Top 30% folded + Triton |
|---:|---:|---:|---:|---:|---:|
| 1 | 268.6 | 134.5 | 495.2 | 339.5 | 208.5 |
| 32 | 324.2 | 445.6 | 556.5 | 744.4 | 266.4 |
| 128 | 313.3 | 439.4 | 547.3 | 749.5 | 253.3 |
| 512 | 685.9 | 791.5 | 1,021.7 | 1,106.9 | 613.4 |

Values are median wall µs per batch, taking the median of the three seed medians. Compare across columns within the same row. The Triton path fuses selection and still uses dense linear layers. The measured difference includes implementation effects. Separate `indexed` results include actual weight gathering. The graph variant at batch 1 cut the MNIST top-30% median to 116.1 µs but raised p95 to 594.5 µs, versus 218.7 µs for eager Triton.

The parity gate checks every tested logit (absolute tolerance 1e-5, relative tolerance 1e-4) and requires all predicted classes to agree. A change in FP32 reduction order near a top-k boundary excluded folded variants for MNIST top 20% at batches 1 and 32 on seed 0. Their timings are absent from the three-seed aggregate. Legacy threshold selection has a separate reference because its tie semantics differ.

The latency screen requires at least 80% of paired blocks on **each** seed to beat the matched baseline by at least 5% and by at least the larger relative median absolute deviation. Each seed's p95 may increase at most 5%. Of 40 sparse combinations, 38 passed numerical checks on every seed for folded Triton, and those 38 passed the latency screen against the unfused PyTorch model. This is a robustness heuristic. Memory and model accuracy require separate review.

The initial four reference reports were reduced again from their checksum-verified raw files with the final reporting code. The update adds per-seed `failed_checks` and the maximum observed persistent allocation for each of 248 eligible CUDA graph entries. All previously published fields matched exactly. Persistent allocation is separate from temporary forward allocation and the CUDA allocator's reserved memory.

## Native CPU latency

The [MNIST](bench-cpu-mnist.json) and [Fashion-MNIST](bench-cpu-fashion.json) reports use the same weights as the GPU study. Each method was checked against unfused PyTorch at batch 1 on all 10,000 test images per seed. The CPU was pinned to core 19. Torch and BLAS ran single-threaded. Each path ran 100 warmups and 16 blocks of 625 images. Input order and timing boundaries were identical. Values below are medians of three seed medians, in µs/image.

| Dataset | Activation | Native dense | Skip hidden zeros | Skip black pixels | Skip both |
|---|---|---:|---:|---:|---:|
| MNIST | ReLU | 40.30 | 37.92 | 24.05 | 20.05 |
| MNIST | Top 30% | 48.27 | 43.86 | 31.04 | 26.22 |
| MNIST | Top 10% | 49.12 | 40.14 | 32.61 | 23.22 |
| Fashion-MNIST | ReLU | 41.94 | 38.18 | 32.75 | 30.10 |
| Fashion-MNIST | Top 30% | 49.81 | 44.77 | 40.16 | 35.79 |
| Fashion-MNIST | Top 10% | 49.94 | 40.37 | 40.85 | 31.90 |

All four paths use the same C++ extension and include selection, indexing, Python call overhead and the output copy. The dense control reads every weight row. Only 19.28% of MNIST input pixels and 50.01% of Fashion-MNIST pixels differ from the normalized background. For background value `c`, the first layer computes `W(x − c) + (b + c W 1)`. The second term is precomputed. This lets the native loop skip black pixels without changing preprocessing. Skipping both kinds of zeros beat the native dense control under the latency screen in all 12 combinations. The ReLU comparison isolates the saving without changing the activation function.

The native implementation is **guarded**. If two positive values near a top-k cutoff are close enough for a rounding change to affect the selected set, the wrapper reruns that image in PyTorch. This guard is a heuristic. All variants must also pass the independent logit and prediction checks. The combined path used 2,458 such fallbacks across 360,000 timed images (0.68%), all charged to wall time. ReLU needed none. See `timed_fallbacks` and `reference_fallbacks` in each aggregate. Excluded methods have no cross-seed timing.

## Selection protocol

The first holdout screen uses seeds 0–2 and a fixed permutation (seed 2026) of each training set, with 55,000 training and 5,000 validation images. Both datasets use 20 epochs, batch 128, FP32 and graph replay with fused Adam. Features are ranked by pixel variance on the 55,000 training examples only. The first two hidden layers share the listed width. The last has half as many units.

Before the follow-up runs, the following rules were fixed for selection.

- Replicate with fresh model seeds 3–10 on that same split. At widths 256 and 512, retain all pixels and test ReLU and 40%, 35%, 30%, 25%, 20%, 15% and 10% kept. At width 1024 test ReLU, 30%, 20% and 10%. At width 256 also test 640 and 704 input features with ReLU, 40% and 30%.
- A candidate passes the accuracy screen when its paired **mean** change is at least −0.20 percentage points on each dataset against the full-input width-256 ReLU. For a claim about the activation alone, also check against ReLU at the same width and feature count. Report dispersion and per-seed deltas. This rule is a practical threshold, not a statistical equivalence test.
- Confirm the lowest mean modeled MAC count among passing candidates (equal dataset weights), the smallest passing hidden keep fraction at full-input width 256 and the highest mean validation accuracy across datasets. Break ties by lower dense MACs, then higher keep fraction. Include the reference and the corresponding same-architecture ReLU controls. Collapse duplicates. Freeze the list before retraining on all 60,000 images with seeds 11–15. Report each final epoch regardless of outcome. The original reproduction has already used the test sets, so this is a follow-up check on familiar benchmarks.
- Treat timing and memory as independent decisions. Screening by MACs alone never establishes a latency win. Use the measured latency gate above on matched weights and data.

### First holdout results

The [126-case screen](validation.json) includes hashes, paired changes and seed-level dispersion. Each row below averages three seeds. Modeled work is relative to the corresponding full-input, width-256 ReLU with the same seed. The model counts the retained input features as dense.

| Input features | Width | Keep | MNIST | Fashion-MNIST | Modeled work, MNIST / Fashion |
|---:|---:|---:|---:|---:|---:|
| 784 | 256 | ReLU | 98.767% | 90.600% | 1.00× / 1.00× |
| 640 | 256 | ReLU | 98.793% | 90.480% | 0.84× / 0.85× |
| 784 | 512 | 30% | 99.027% | 90.900% | 2.18× / 2.16× |
| 784 | 512 | 10% | 98.780% | 90.420% | 1.86× / 1.83× |
| 784 | 1024 | ReLU | 99.053% | 91.300% | 5.76× / 5.94× |

At width 256, dropping to 512 pixels cost 0.71 percentage points on Fashion-MNIST. At width 512, keeping 10% of hidden activations passed the original width-256 margin but lost 0.57 points on Fashion-MNIST against the same-width ReLU. The larger dense layers explain the higher absolute MAC counts.

## Precision experiment

Use `sparsity-precision --study runs/val-784-256.json --out runs/precision-256.json` on a current FP32 study with saved weights. The command checks the dataset and checkpoint hashes, reproduces each study accuracy at its original evaluation batch size, and evaluates FP32 and BF16 on every image for each requested shape, including the final partial batch. Count both newly correct and newly incorrect predictions. A small net difference can mask many changed predictions. BF16 is a separate trade-off with a 0.20-point mean accuracy margin, never a parity-preserving implementation.

The timer starts with pinned FP32 host input and ends with synchronized FP32 host logits. It includes column selection and precision conversions. Parameters and BatchNorm buffers are cast once. Peak incremental forward allocation excludes the resident weights and I/O buffers. Timed batches are full. Each group is saved atomically. If interrupted, retain the incomplete output and choose a fresh path for a rerun.

### Eight-seed replication and frozen test shortlist

The [second screen](replication.json) completed 416 training runs over 26 settings and eight new seeds on the same holdout. Nineteen settings met the shared mean accuracy margin. At the original width, 30% passed and 25% missed it, with Fashion-MNIST changes of −0.180 and −0.310 points. The 30% change had a paired SD of 0.333 points. Variation across seeds is large relative to the margin.

The table below freezes the test shortlist from the selection rules above. Each row will use the full training set and seeds 11–15. All candidates will run at the existing 20-epoch budget with graph training and the stable PyTorch selector. No hyperparameters will be tuned from this follow-up.

| Pixels | Width | Keep | Selection reason | Holdout MNIST | Holdout Fashion | Modeled MACs, MNIST / Fashion relative to baseline |
|---:|---:|---|---|---:|---:|---:|
| 784 | 256 | ReLU | Shared baseline | 98.793% | 90.635% | 1.000 / 1.000 |
| 784 | 256 | 30% | Smallest passing keep fraction at the original shape | 98.763% | 90.455% | 0.970 / 0.956 |
| 640 | 256 | ReLU | Matched pixel control | 98.748% | 90.498% | 0.844 / 0.847 |
| 640 | 256 | 40% | Lowest mean modeled MACs among passing settings | 98.800% | 90.450% | 0.841 / 0.834 |
| 784 | 1024 | ReLU | Highest mean accuracy across datasets | 99.100% | 91.215% | 5.775 / 5.940 |

The 640-pixel top-40% candidate saved about 16% of modeled MACs against the shared baseline. Most of the reduction came from removing input columns. With the same 640 input pixels, the two activation choices were much closer. The sensitivity to seeds matters here too. On Fashion-MNIST the shared-baseline change was −0.185 points with a paired SD of 0.385.

## Where CUDA time goes

The [stage measurements](stages.json) isolate the first activation and the following hidden-to-hidden projection. Each cell is the median wall time per call across eight blocks of 100 repetitions on precomputed GPU inputs. Each block synchronizes once. MNIST seed 0, 30% kept, eager FP32. Width 256 uses the reference test weights, while wider models use validation checkpoints. These probes explain costs within a row. They cannot establish end-to-end speed or be summed to predict it.

| Width | Batch | Stable selection (µs) | Triton selection (µs) | Gather rows (µs) | Compact BMM (µs) | Dense linear (µs) |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 91.93 | 30.33 | 10.78 | 28.17 | 13.74 |
| 256 | 512 | 180.09 | 30.35 | 299.61 | 246.20 | 57.25 |
| 512 | 512 | 194.17 | 30.53 | 1,177.26 | 972.75 | 104.84 |
| 1024 | 512 | 252.52 | 51.99 | 4,791.65 | 3,855.79 | 250.35 |

At width 1024 and batch 512, gathering 307 FP32 rows per image materializes 614 MiB before multiplication. The gather alone took about 19 times as long as the dense projection. This is why the direct compact kernel reads selected rows inside the reduction. The separate unfolded Triton path changes only selection, preserving the original linear and BatchNorm operation order.

## Does direct indexing beat fused dense inference?

The [crossover report](crossover.json) compares two implementations of the same trained top-k network. Both use Triton selection. The fused dense path (`triton_model`) preserves the original PyTorch linears and BatchNorm. The compact path (`triton_compact`) packs selected values and indices, then reads the required rows inside the CUDA kernel. These comparisons use `da599da`, 30 warmups, eight rotated blocks of 100 batches and seeds 0–2. The pool is the first 1,024 images of each evaluation split. Timings include transfers and synchronization. Measurements from different runs or shapes are not timing pairs.

The sweep covered 360 seed-level cases, including ReLU controls. In the 88 sparse dataset, shape, keep and batch combinations, the unfolded selector matched reference logits exactly on all seeds. Compact inference met the tolerance in 87. On MNIST test data, seed 0 at 20% kept and batch 1, its largest logit error was 0.01457. Predictions still agreed, but the logit error disqualified the pair.

| MNIST validation, 10% kept | Batch | Fused dense (µs) | Direct compact (µs) | Additional forward memory, dense → compact |
|---|---:|---:|---:|---:|
| Width 256 | 1 | 361.8 | 405.4 | 4 → 5 KiB |
| Width 256 | 512 | 379.8 | 412.4 | 1,026 → 1,224 KiB |
| Width 512 | 512 | 880.6 | 465.5 | 2,052 → 2,456 KiB |
| Width 1024 | 128 | 902.8 | 410.0 | 1,032 → 1,228 KiB |
| Width 1024 | 512 | 1,541.1 | 1,560.7 | 5,064 → 5,872 KiB |

In eager execution the compact path passed the latency screen against fused dense in **0 of 16** validation combinations at width 256, **10 of 16** at 512 and **6 of 16** at 1024. At width 1024, batch 128 and 10% kept, every one of the 24 paired blocks cleared the noise threshold on each dataset. Peak intermediate memory increased by about 19% for that MNIST case. A faster kernel alone does not satisfy the default-selection criteria. The comparison also says nothing about whether a 10% model is accurate enough. See the separate accuracy screen above.

## Compact CUDA inference with fused normalization

The [six portable reports](compact-memory/README.md) repeat the width screen at `26e81db`. Each report opens in **Open JSON**. The 216 seed-level cases include ReLU controls and two keep fractions on both datasets at four batch sizes and three widths. Each method checks all 5,000 validation images per seed including the partial final batch. Timing uses complete batches, 30 warmups and ten rotated blocks of 100 samples. The reference below is `triton_model`, with dense linear layers, PyTorch BatchNorm and an exact fused selector.

| Eager path, both datasets | Pass numerical checks / 48 | Pass latency vs reference / 48 | Lower temporary allocation / 48 |
|---|---:|---:|---:|
| Compact indices, separate BatchNorm | 43 | 14 | 0 |
| Compact indices, BatchNorm fused into selection | 39 | 37 | 39 |

The new compact loop releases the previous projection before computing the next one. The separate BatchNorm version matched the reference's peak additional allocation in all 43 eligible groups. Fusing normalization reduced the median ratio to 59.5% of the reference across 39 eligible groups. Memory counts additional allocated bytes during an eager forward pass, excluding resident parameters. Graph pools and setup costs are reported separately. Graph replay changed the latency result to 8/48 and 19/48 respectively against the replayed reference.

| MNIST, 10% kept | Batch | Fused dense (µs) | Compact (µs) | Compact + fused BN (µs) | Peak extra KiB, dense → fused BN |
|---|---:|---:|---:|---:|---:|
| Width 256 | 1 | 365.51 | 412.05 | 317.17 | 4 → 2 |
| Width 256 | 512 | 384.58 | 420.45 | 322.56 | 1,026 → 612 |
| Width 512 | 128 | 494.38 | 444.15 | 334.66 | 516 → 307 |
| Width 1024 | 128 | 903.96 | 416.93 | 343.53 | 1,032 → 614 |
| Width 1024 | 512 | 1,637.49 | 1,612.38 | 1,476.19 | 4,104 → 2,456 |

The [width-1024 MNIST run](compact-memory/bench-lean-val-784-1024-mnist.json) at batch 128 passed all 30 paired blocks against both controls. Wall p95 dropped from 1,325.49 to 360.77 µs. At batch 512 the median improved but the latency gate failed. The two paths use different FP32 reduction orders. All nine fused-BN exclusions were at 30% kept. Across their 12 failed seed checks the predicted class always agreed, but logit error reached 0.0793. Keep this path opt-in and check logits on representative data. The unfolded selector matched exactly everywhere.

### What does a close-cutoff guard cost?

The [guard experiment](../../docs/reproduce.md#check-close-top-k-cutoffs) reran the two larger widths at 30% kept on all three validation seeds. It compares eager paths only. Near a top-k tie, the guarded variant reruns the whole batch through the unfolded selector at the original shape. Synchronized wall time includes the host decision and any rerun. Each method has 30 warmups and 12 blocks of 100 timed batches.

| Hidden widths | MNIST report | Fashion-MNIST report | Guarded groups passing parity | Latency wins vs fused dense |
|---|---|---|---:|---:|
| 512 × 512 × 256 | [MNIST](cutoff-guard/bench-guarded-val-784-512-mnist.json) | [Fashion](cutoff-guard/bench-guarded-val-784-512-fashion.json) | 8/8 | 0/8 |
| 1024 × 1024 × 512 | [MNIST](cutoff-guard/bench-guarded-val-784-1024-mnist.json) | [Fashion](cutoff-guard/bench-guarded-val-784-1024-fashion.json) | 8/8 | 0/8 |

The unguarded fused-normalization path failed the logit check in nine groups. The guard recovered all nine, but triggered on **41,996 of 57,600 timed batches**. At width 1024, batch 128 on MNIST, it reran all 3,600 timed batches. Median wall time increased from 905.55 µs for the unfolded selector to 2,003.50 µs with the guard. A single close cutoff can cause every image in the batch to run twice. For this workload, use the unfolded selector when matching reference logits matters.

Verification and timing have different batch distributions. Verification visits every validation image, including an overlapping last batch for incomplete shapes. Timing cycles through full batches for exactly 1,200 calls per seed and setting. The fallback fraction is a property of this timing schedule. It does not estimate how often a single image has an ambiguous cutoff.

## Training wall time

The [fused Adam](adam-fused.json) and [CUDA graph](adam-replay.json) comparisons used the same default Adam control. Each configuration ran 20 epochs, scoring the full 5,000-image holdout each epoch. Timings cover that whole loop, including capture. They exclude interpreter startup, data loading, model construction, weight export and CPU latency checks. The three modes rotated first, second and third position across seeds 0–2, with a separate process for each seed and mode. A one-epoch warmup per mode ran separately. Each process trained both datasets with ReLU and 30% kept.

| Validation task | Default Adam (s) | Fused Adam (s) | Fused + graph (s) | Median paired speedup, graph vs default | Mean accuracy change (pp) |
|---|---:|---:|---:|---:|---:|
| MNIST ReLU | 17.33 | 14.29 | 5.79 | 2.99× | −0.033 |
| MNIST top 30% | 20.66 | 17.79 | 7.10 | 2.91× | +0.027 |
| Fashion-MNIST ReLU | 16.38 | 13.51 | 4.98 | 3.29× | −0.013 |
| Fashion-MNIST top 30% | 20.64 | 17.73 | 7.05 | 2.93× | +0.060 |

Times are medians of the three seeds. The two fused configurations produced identical accuracy curves in all 12 matched cases. Graph replay raised peak CUDA allocation by about 64 MiB relative to default Adam. Fused mode also changes capturability and learning-rate storage. Use `--train-graph` when training these small networks on CUDA with sufficient memory.

## CPU architecture sweep

The [90 matched validation benchmarks](cpu-architectures.json) include three seeds per setting and all 5,000 holdout images. Timings include selection from the full 784-pixel vector. The native implementation is the original guarded version at `da599da`. Eight blocks of 625 images followed 100 warmups on core 19. Values are the median of three per-seed medians in µs per image. Each pair compares native dense with the same network skipping background and hidden zeros.

| Pixels | Width | Keep | MNIST dense → skip | Fashion-MNIST dense → skip |
|---:|---:|---|---:|---:|
| 784 | 256 | ReLU | 40.85 → 20.34 | 41.81 → 30.08 |
| 640 | 256 | ReLU | 38.48 → 21.68 | 38.75 → 31.55 |
| 512 | 256 | ReLU | 34.19 → 21.52 | 34.75 → 28.91 |
| 784 | 512 | ReLU | 112.32 → 54.35 | 116.26 → 78.98 |
| 784 | 512 | 10% | 136.38 → 48.00 | 132.91 → 67.95 |
| 784 | 1024 | ReLU | 361.86 → 177.22 | 365.47 → 237.68 |
| 784 | 1024 | 10% | 411.50 → 121.13 | 399.88 → 166.54 |

All 30 dataset/shape/activation combinations cleared the latency screen relative to their native dense controls. The lower modeled work of 640 retained pixels did not translate into lower skip-path latency on either dataset. Extracting columns has a cost and full-input skipping already avoids many low-variance pixels. The wide 10% networks were faster than same-width ReLU on the skip path but lost accuracy on Fashion-MNIST. Cross-architecture figures are descriptive because the paired order was within each model.

### BF16 trade-off on the holdout

The [precision sweep](precision.json) evaluated all 5,000 holdout images per seed and shape, including partial batches. It compared the unfused eager PyTorch network at two precisions, with the same FP32 checkpoint restored for each pair. The 216 paired cases used widths 256, 512 and 1024, ReLU, 30% and 10% kept, both datasets, four batch sizes and seeds 0–2. The timing protocol used 30 warmups and eight alternating blocks of 100 full batches, including FP32 host transfers and casts.

| Batch | Dataset/width/activation groups passing latency | Mean BF16 accuracy change across groups (range, pp) | Changed predictions across 270,000 evaluations |
|---:|---:|---:|---:|
| 1 | 0 / 18 | −0.060 to +0.020 | 304 |
| 32 | 18 / 18 | −0.060 to +0.020 | 304 |
| 128 | 16 / 18 | −0.060 to +0.020 | 324 |
| 512 | 17 / 18 | −0.060 to +0.033 | 317 |

All 72 group means met the 0.20-point accuracy margin. Predictions changed in 68 of those groups. These counts reuse images across models and seeds. They do not represent independent examples. At width 1024 and batch 512, MNIST ReLU fell from 1,291.1 to 325.8 µs per batch. At batch 1 the same model moved from 273.3 to 275.6 µs. BF16 can help at larger batches when such prediction changes are acceptable. The exact FP32 path remains available.

### Exact training-mask ablation

We then held graph replay and fused Adam fixed, varying only the top-k mask used while training. The Triton path emits a Boolean mask and lets PyTorch differentiate the selected positive values. The portable selector runs during evaluation. At each width, seeds 0–3 used both modes in alternating order. The 96 runs at `f179a8c` used fresh processes per seed and mode, a separate one-epoch warmup per mode and width, 20 timed epochs, and the training holdout. The training timer includes any remaining in-process compilation.

| Width | Keep | MNIST sort → mask (s) | MNIST paired speedup | Fashion sort → mask (s) | Fashion paired speedup |
|---:|---:|---:|---:|---:|---:|
| [256](training-mask-256.json) | 30% | 7.93 → 6.92 | 1.15× | 7.06 → 5.29 | 1.34× |
| 256 | 10% | 7.08 → 5.26 | 1.35× | 7.09 → 5.28 | 1.34× |
| [512](training-mask-512.json) | 30% | 9.30 → 8.06 | 1.16× | 8.40 → 7.22 | 1.18× |
| 512 | 10% | 8.43 → 7.20 | 1.32× | 9.47 → 7.21 | 1.32× |
| [1024](training-mask-1024.json) | 30% | 17.08 → 15.13 | 1.13× | 16.22 → 13.71 | 1.19× |
| 1024 | 10% | 16.17 → 13.49 | 1.20× | 16.20 → 13.73 | 1.20× |

Every one of the 48 pairs produced byte-identical saved checkpoints, matching accuracy curves and identical measured activity. The mask was faster in all 48 pairs, with no increase in peak allocated bytes. Times are medians. The speedup column takes the median of the paired ratios, which can differ from the ratio of the displayed times. Use `--train-graph --train-triton` on a compatible CUDA installation to run this combination.

## Optimized CPU paths

The [MNIST](bench-optimized-reference-mnist.json) and [Fashion-MNIST](bench-optimized-reference-fashion.json) repeats at `8221db9` include the original and optimized loops in the same rotation on the reference test weights. Every method was checked on 10,000 images per seed. The timing used 100 warmups and 20 blocks of 500 images per path, batch 1, pinned to core 19. Times below are medians of per-seed statistics, in µs/image.

| Activation | Original skip | Optimized dense | Optimized skip | Optimized p95, dense → skip | Optimized dense / skip |
|---|---:|---:|---:|---:|---:|
| MNIST ReLU | 20.16 | 35.95 | 12.27 | 37.47 → 14.34 | 2.93× |
| Fashion-MNIST ReLU | 30.18 | 36.34 | 20.58 | 37.43 → 25.25 | 1.77× |
| MNIST top 30% | 26.22 | 47.70 | 23.22 | 55.52 → 29.22 | 2.05× |
| Fashion-MNIST top 30% | 35.75 | 48.54 | 31.92 | 56.90 → 41.25 | 1.52× |

The new dense loop reuses input indices. The skip loop retains ascending row order and combines the ReLU test with collecting the next layer's positive indices. It avoids the separate scan that previously copied all positive values into scratch space. The optimized skip path passed the latency gate against optimized dense in all 12 groups. It also passed against the previous skip loop in 11 of 12. The improvement for Fashion-MNIST at 5% kept was too small to pass consistently. Both skip versions made the same number of guarded fallbacks in every seed and setting.

## Final test with fresh seeds

The [five-setting confirmation](confirmation.json) used the shortlist committed at `3e23d84`, before retraining. All 50 cases completed with seeds 11–15. They used 60,000 training examples and the 10,000-image test split. The 20-epoch protocol still logged evaluation every epoch. The table reports the last epoch regardless of the curve. Accuracy is mean ± sample SD. Paired changes are relative to the full-input width-256 ReLU.

| Pixels | Width | Keep | MNIST accuracy | Fashion-MNIST accuracy | Change (pp), MNIST / Fashion |
|---:|---:|---|---:|---:|---:|
| 784 | 256 | ReLU | 98.646 ± 0.053% | 90.346 ± 0.185% | 0 / 0 |
| 784 | 256 | 30% | 98.620 ± 0.044% | 90.224 ± 0.057% | −0.026 / −0.122 |
| 640 | 256 | ReLU | 98.664 ± 0.022% | 90.122 ± 0.209% | +0.018 / −0.224 |
| 640 | 256 | 40% | 98.702 ± 0.044% | 90.258 ± 0.172% | +0.056 / −0.088 |
| 784 | 1024 | ReLU | 98.910 ± 0.049% | 91.020 ± 0.104% | +0.264 / +0.674 |

The lowest-work selection, 640 pixels and 40% kept, passed both mean accuracy checks at 84.08% and 83.48% of the baseline's modeled work. On Fashion-MNIST its paired SD was 0.272 points, larger than the observed 0.088-point difference. The 640-pixel ReLU missed the margin by 0.024 points on Fashion-MNIST. The wider ReLU achieved the highest mean accuracy while using roughly 5.7–5.9 times the modeled work. The five seeds quantify initialization variability on these benchmarks. They do not establish generalization to other datasets.

### Installed-wheel reproduction

The [reproduction record](wheel-reproduction.json) compares the 50 original finalists with a fresh training run from the installed wheel built at `f70d402`. The repeat used the [published commands](../../docs/reproduce.md#confirm-selected-models-and-time-raw-images) from outside the source checkout, in a separate output directory, on the same Spark. No checkpoints were resumed. All 50 pairs had identical checkpoint SHA-256 hashes, per-epoch accuracy, layer activity, modeled work and selected pixels. The study files have different timing and source metadata. This checks repeatability on the same software and hardware. It does not establish bitwise reproducibility across GPU models or library versions.

### Which finalist runs fastest on CPU?

The [six matched CPU reports](final-cpu/README.md) time the same 50 checkpoints on core 19. Each seed used 100 warmups and 20 rotated blocks of 500 normalized images. Values are median batch-one wall times in µs, including column selection and any PyTorch fallbacks. The dense and skip columns use the optimized native loops. Comparisons across different models are descriptive.

| Pixels | Width | Keep | MNIST dense → skip | Fashion-MNIST dense → skip |
|---:|---:|---|---:|---:|
| 784 | 256 | ReLU | 36.48 → 12.35 | 35.89 → 21.09 |
| 784 | 256 | 30% | 47.28 → 23.39 | 48.90 → 32.26 |
| 640 | 256 | ReLU | 33.38 → 13.81 | 33.23 → 22.13 |
| 640 | 256 | 40% | 39.46 → 20.14 | 42.85 → 30.86 |
| 784 | 1024 | ReLU | 339.15 → 142.16 | 341.12 → 201.01 |

All ten skip paths passed the latency screen against the matched dense loop. Among the skip paths, the 784-pixel width-256 ReLU was fastest on every seed for both datasets. The 640-pixel top-40% model used fewer modeled MACs but cost 63% more time on MNIST and 46% more on Fashion-MNIST. The full-input skip path already avoids black pixels. Selecting 640 columns and ranking hidden activations add work. Three top-k groups excluded unguarded NumPy variants after failed parity checks. The optimized native paths passed throughout.

### When does input skipping help?

The [input-density experiment](input-density.json) holds hidden-layer skipping on and changes only the first-layer implementation. Both paths use the same five full-input, width-256 ReLU checkpoints per dataset. For each of 1,000 synthetic images, a fixed random permutation determines which pixels turn on as density increases. Nonzero brightnesses are fixed between 1 and 255. The same images are normalized separately for each dataset. All 110,000 image/checkpoint comparisons passed the logit and class checks for both methods.

| Nonzero pixels | MNIST hidden-only → both (µs) | Fashion-MNIST hidden-only → both (µs) |
|---:|---:|---:|
| 0 / 784 | 31.94 → 8.91 | 32.08 → 9.07 |
| 157 / 784 | 30.83 → 13.80 | 30.82 → 14.34 |
| 392 / 784 | 29.38 → 20.05 | 29.75 → 21.31 |
| 549 / 784 | 29.01 → 24.35 | 29.36 → 25.71 |
| 627 / 784 | 28.94 → 26.29 | 29.30 → 27.73 |
| 706 / 784 | 28.91 → 27.95 | 29.09 → 29.04 |
| 784 / 784 | 28.86 → 29.12 | 29.04 → 29.78 |

The last tested density to pass the latency screen was **627/784 (about 80%)** for MNIST weights and **549/784 (about 70%)** for Fashion-MNIST weights. The fully populated input was slightly slower with skipping. The synthetic pixels are scattered uniformly. Real images have spatial structure and different hidden activity, so these observations are specific to this probe. Each median uses five seed medians after 50 warmups and ten paired blocks of 100 normalized images. The timer includes the Python binding. See the [standalone script](../../docs/input_density.py).

### Raw-image API

The [installed predictor comparison](confirmation.json) starts with one in-memory 28×28 byte image. Timing includes shape and type validation, normalization, saved pixel selection, the native network, guarded fallbacks and finite-output checks. Each cell below shows the original wrapper → revised wrapper, in µs per call. Both use the same optimized C++ loop. The revision uses a one-dimensional lookup and returns the independent output directly, saving a second copy.

| Pixels | Width | Keep | MNIST median | Fashion-MNIST median | Revised p95, MNIST / Fashion |
|---:|---:|---|---:|---:|---:|
| 784 | 256 | ReLU | 21.44 → 17.94 | 30.34 → 26.54 | 20.19 / 31.65 |
| 784 | 256 | 30% | 32.46 → 28.96 | 42.05 → 37.86 | 36.56 / 48.63 |
| 640 | 256 | ReLU | 21.97 → 18.85 | 30.30 → 27.17 | 21.07 / 31.68 |
| 640 | 256 | 40% | 28.32 → 25.14 | 39.34 → 36.13 | 31.39 / 45.39 |
| 784 | 1024 | ReLU | 154.05 → 147.79 | 210.16 → 204.31 | 163.91 / 229.60 |

The two wrappers returned byte-identical logits on all 500,000 checks and made the same 2,164 timed fallbacks per wrapper. Every predicted class matched single-image CPU PyTorch. Maximum absolute logit error was 0.00000644. All 50 checkpoints reproduced the study's correct-image counts. Both versions saw the same data in 20 rotated blocks of 500 calls per seed on core 19. The revised path passed the latency screen in all eight width-256 groups. Neither width-1024 group cleared it. The table reports the median of the five seed statistics for each metric. See the [commands and timing boundaries](../../docs/reproduce.md#confirm-selected-models-and-time-raw-images).
