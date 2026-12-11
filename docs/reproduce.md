# Reproduce the DGX Spark study

Use a clean checkout on the Spark. All paths below are relative to the working directory on that machine. Keep run directories separate from the packaged reports. New outputs must have fresh names.

## Environment

The measured machine was an NVIDIA GB10 on aarch64 Linux with CUDA 13.0 and driver 580.82.09. From the repository root, create a virtual environment, then install a CUDA build before the project. The optional native extension needs a C++17 compiler with GCC-compatible flags.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install ".[dashboard,dev]"
python -m pip install ./native
python -c 'import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name())'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The [original package inventory](../environments/spark-freeze.txt) predates the optional extension, built with pybind11 3.1.0. Package versions may move in a new environment. Pip reported a cuSPARSELt platform-tag warning on our machine. [Details and checks](../results/spark/README.md) are recorded alongside the results. No step requires system configuration changes.

Run the [small example](../README.md#run-a-small-experiment) first. Omit `--offline` on the first use of each dataset. The default path is `data/`. Pass the same `--data` directory to the study, benchmark and profiler. The commands below pin core 19, one of the high-frequency cores on the measured Spark. Check CPU affinity before reusing that choice elsewhere. Run one timed process at a time.

## Reproduce the 36-cell grid

```sh
taskset -c 19 sparsity-study --device cuda --checkpoints --out runs/reference.json
```

Both datasets use 20 epochs, a batch size of 128, seeds 0–2, FP32, Adam, cosine learning-rate decay, label smoothing 0.05, dropout 0.2 and widths 256, 256, 128. The six keep fractions are 1, 0.5, 0.3, 0.2, 0.1 and 0.05. Initialization and shuffled order are paired at each seed. The original protocol evaluates all test images after each epoch. Choose the last epoch unconditionally. The study includes a quick CPU timing for each completed case by default. Use independent timing runs below for speed claims.

To recover an interrupted study, append `--resume` to the same command at the same source revision. The manifest records completed and missing cases. It verifies the summary and checksums of any saved weights. Training resumes at the first missing case. To reproduce the historical files as closely as possible, use the revisions in the [measurement notes](../results/spark/README.md). The current code can run the same protocol with a new output path. Timestamps, timing, software fingerprints and floating-point outcomes can vary.

## Time the same weights

```sh
for ds in mnist fashion; do
  for seed in 0 1 2; do
    taskset -c 19 sparsity-bench --study runs/reference.json --dataset "$ds" --seed "$seed" \
      --backend cpu --native --images 10000 --warmup 100 --blocks 16 --samples 625 \
      --out "runs/cpu-$ds-$seed.json"
    taskset -c 19 sparsity-bench --study runs/reference.json --dataset "$ds" --seed "$seed" \
      --backend cuda --triton --images 1024 --batches 1 32 128 512 --warmup 30 --blocks 13 --samples 100 \
      --out "runs/gpu-$ds-$seed.json"
  done
  for backend in cpu gpu; do
    sparsity-report --study runs/reference.json --out "runs/report-$backend-$ds.json" \
      runs/"$backend-$ds"-*.json
  done
done
```

The generated `report-*.json` files correspond to the bundled `bench-*.json` files. The CPU command above reproduces the original extension comparison. For a second run, use fresh filenames such as `runs/optimized-reference-$ds-$seed.json` and adapt the report glob and destination to match. To reproduce the **current README numbers**, replace `--native --images 10000 --warmup 100 --blocks 16 --samples 625` with `--native-optimized --images 10000 --warmup 100 --blocks 20 --samples 500`. Compare `native_both_opt` with `native_dense_opt`. The CPU extension uses folded BatchNorm, transposed weights and a guard around close top-k cutoffs. Wall time includes fallbacks. Remove `--native` for the PyTorch and NumPy paths alone.

The default CUDA set includes folded and indexed methods. `--triton` adds a fused selector. In a separate run, replace `--triton` with `--direct`, use ten blocks and choose new output names. The direct set includes the unfolded selector and two compact indexed matrix-vector kernels. They read selected weight rows without allocating a batch × k × width gather. The `triton_compact_bn` variant also applies the evaluation BatchNorm scale and shift while selecting activations. Rounding can change near ties. Both compact paths must pass the tolerance and prediction checks. The unfolded `triton_model` path requires zero logit error. The original crossover at `da599da` used eight blocks before the additional variant was introduced. Compare graph replay with graph replay and eager with eager. Check graph construction, persistent allocation and p95 separately before deploying.

A timing path must predict the same classes as its reference and meet the stated logit tolerance on the input pool. A missing timing can indicate a failed check. Read `excluded` and `failed_checks` before comparing rows. The seed report requires every seed listed in the source study. For CPU performance on new inputs, repeat the checks on a representative deployment sample.

## Profile and select architectures

```sh
taskset -c 19 sparsity-profile --study runs/reference.json --dataset mnist --seed 0 \
  --triton --blocks 8 --repeats 100 --out runs/profile.json
for spec in "784 256" "512 256" "784 512" "784 1024" "640 256" "392 256" "256 256"; do
  set -- $spec
  taskset -c 19 sparsity-study --offline --device cuda --checkpoints --train-graph \
    --validation-size 5000 --input-features "$1" --hidden-dims "$2" "$2" "$(($2 / 2))" \
    --sparsity 1 0.3 0.1 --seeds 3 --epochs 20 --no-cpu-latency --out "runs/val-$1-$2.json"
done
sparsity-compare --baseline runs/val-784-256.json --out runs/validation.json \
  runs/val-512-256.json runs/val-784-512.json runs/val-784-1024.json \
  runs/val-640-256.json runs/val-392-256.json runs/val-256-256.json
```

The holdout permutation uses seed 2026. Column selection sees only training images. Stage profiles isolate operations using repeated inputs. Their timings do not sum to end-to-end latency. Open the comparison JSON through the explorer and inspect the paired changes for both datasets.

- `--fused-adam` enables fused, capturable Adam with a tensor learning rate. `--train-graph` includes this option and captures full training batches after three eager updates. Partial batches execute eagerly.
- `--train-triton` enables a CUDA mask kernel during training for widths up to 4096. The mask selects positive slots in stable index order. PyTorch propagates gradients through the selected values. Evaluation and checkpoints use the portable reference path. The first run can include JIT compilation.
- `sparsity-precision --study runs/val-784-256.json --out runs/bf16-256.json` compares native BF16 and FP32 across the full evaluation split. It reports agreement, lost and gained predictions, accuracy and latency. See [precision boundaries](../results/spark/README.md#precision-experiment).

Study files can be shared without weights for inspection. For a new benchmark, retain the original JSON and sibling weights directory together. Only load trusted checkpoints.

## Reproduce the compact CUDA screen

Use the validation studies above with 784 input pixels. This loop covers the 216 cases in the [compact-memory reports](../results/spark/compact-memory/README.md). Each dataset and width produces a portable benchmark JSON. Compare `triton_compact_bn` against `triton_model` with `vs_fused_dense`, and against `triton_compact` with `vs_compact`. The equivalent graph comparisons use the `_graph` suffix.

```sh
for width in 256 512 1024; do
  study="runs/val-784-$width.json"
  for ds in mnist fashion; do
    stem="lean-val-784-$width-$ds"
    for seed in 0 1 2; do
      taskset -c 19 sparsity-bench --study "$study" --dataset "$ds" --seed "$seed" \
        --backend cuda --direct --images 5000 --warmup 30 --blocks 10 --samples 100 \
        --batches 1 32 128 512 --out "runs/$stem-$seed.json"
    done
    sparsity-report --study "$study" --out "runs/bench-$stem.json" runs/"$stem"-*.json
  done
done
```

### Check close top-k cutoffs

Add `--guarded` to `--direct` for an eager FP32 ablation. The flag adds `triton_compact_bn_guarded` alongside its unguarded control. At each layer it compares the kth value with the largest rejected positive activation. Any positive gap or tie within `5e-5 × max(1, cutoff)` triggers a full-batch recomputation through `triton_model`. This heuristic can miss errors. The usual parity checks and exclusions still apply.

The guard allocates a scalar flag and reads it on the host once per call. It cannot replay inside a CUDA graph. Compare synchronized wall time, since the CUDA event interval also spans the host decision. Fallback counts refer to batches. The last verification batch may include overlapping inputs to keep its shape fixed. Only its new rows contribute to parity, and any of its rows can trigger a fallback. The memory probe repeats that batch. See `memory_probe_fell_back` and `fallback_batch_indices` for details.

To repeat the guard sweep, adapt the preceding loop to widths 1024 and 512. Use a new filename prefix such as `guarded-val-784`, keep `--direct`, add `--guarded --no-graphs --sparsity 0.3` and change to `--blocks 12`. The additional paired comparison `vs_unguarded` is available only when the unguarded model passed on every seed.

## Confirm selected models and time raw images

Freeze the shortlist with validation data before using this test protocol. The three commands below reproduce the five settings in the [confirmation](../results/spark/confirmation.json). Each uses the full training split, evaluates all 10,000 test images and saves final weights for five new seeds. Use a fresh output directory for a new experiment.

```sh
confirm_study() {
  taskset -c 19 sparsity-study --offline --device cuda --train-graph --checkpoints \
    --epochs 20 --batch-size 128 --seed-start 11 --seeds 5 --validation-size 0 \
    --no-cpu-latency "$@"
}
confirm_study --input-features 784 --hidden-dims 256 256 128 --sparsity 1 0.3 --out runs/confirm-784-256.json
confirm_study --input-features 640 --hidden-dims 256 256 128 --sparsity 1 0.4 --out runs/confirm-640-256.json
confirm_study --input-features 784 --hidden-dims 1024 1024 512 --sparsity 1 --out runs/confirm-784-1024.json
taskset -c 19 python -m sparsity_lab.predict_check --baseline runs/confirm-784-256.json \
  --blocks 20 --warmup 100 --compare-lookup --out runs/confirmation.json \
  runs/confirm-640-256.json runs/confirm-784-1024.json
```

The last command requires the native extension and cached datasets. It verifies data and weight hashes, checks every class and logit against single-image CPU PyTorch, and rejects a change of more than one correct prediction per seed relative to the study's batched score. The reference normalizes the pixels independently of the optimized lookup table. Loading, reference evaluation and warmup occur outside timing.

`--compare-lookup` also loads a separate copy of each network with the original NumPy array indexing and extra output copy. It requires byte-identical logits and matching fallback counts. The comparison isolates the Python wrapper changes. The native implementation is identical. Omit the flag to time just the current API. Ten networks are resident with the flag and five without it, so compare versions within the same run.

Each timed call starts with one in-memory `uint8` image and ends when the API returns validated logits. The 20 blocks rotate model order and cover 500 images each. All settings see each test image once in the same order. Open the output in the explorer to switch between raw latency and modeled work. The latency chart uses the accuracy observed through the API, with one sample standard deviation across seeds. Median and p95 each use the median of the corresponding per-seed statistic. Fallback counts exclude verification and warmup.

To reproduce the [normalized-input CPU comparison](../results/spark/final-cpu/README.md) on the same weights, run the following with the same CPU affinity and thread settings.

```sh
for shape in 784-256 640-256 784-1024; do
  study="runs/confirm-$shape.json"
  for ds in mnist fashion; do
    stem="final-cpu-confirm-$shape-$ds"
    for seed in 11 12 13 14 15; do
      taskset -c 19 sparsity-bench --study "$study" --dataset "$ds" --seed "$seed" \
        --backend cpu --native-optimized --images 10000 --warmup 100 --blocks 20 --samples 500 \
        --out "runs/$stem-$seed.json"
    done
    sparsity-report --study "$study" --out "runs/bench-$stem.json" runs/"$stem"-*.json
  done
done
```

### Isolate input density

From the repository root with the package and native extension installed, run the following after training the full-input ReLU finalists. This synthetic stress test changes the number of nonzero pixels and keeps hidden-layer skipping enabled in both arms. It measures normalized-input wall time, including the call into C++.

```sh
taskset -c 19 python docs/input_density.py --study runs/confirm-784-256.json --out runs/input-density.json
```

The [published density results](../results/spark/README.md#when-does-input-skipping-help) use seed 2026 for the synthetic inputs. The study provides the five sets of weights. A group has a latency summary only when all its checkpoints pass parity on all 1,000 images.

## Pair training runs

Change one training setting while keeping the split, widths, epochs, seeds and execution environment fixed. Save each run under its own name. For example, compare two 20-epoch graph runs with and without the training mask kernel.

```sh
taskset -c 19 sparsity-study --offline --device cuda --train-graph --validation-size 5000 \
  --sparsity 0.3 0.1 --checkpoints --no-cpu-latency --out runs/sort.json
taskset -c 19 sparsity-study --offline --device cuda --train-graph --train-triton --validation-size 5000 \
  --sparsity 0.3 0.1 --checkpoints --no-cpu-latency --out runs/mask.json
sparsity-training-report --baseline runs/sort.json --candidate runs/mask.json --out runs/training.json
```

For timing studies, warm each kernel configuration, use a separate process per seed, alternate order and pass each arm's list of JSON files to the report. The reported speedup is the median of paired baseline/candidate time ratios. The timer includes training, evaluation, graph capture and compilation that happens in the loop. It excludes loading data and writing checkpoints. Peak CUDA allocation is a whole-process high-water mark since the start of each case. The report checks any saved weights against their digests. Identical files prove byte equality. Different serialization can produce different hashes even for equal tensors.

### Native CPU ablation

Use `--native-optimized` in place of `--native` to include two more C++ variants. Rebuild `./native` after changing its source. The optimized dense path reuses identity indices. The optimized skip path collects positive indices directly from each hidden ReLU layer, removing a separate activation pass. Both preserve the original four-row accumulation order. The top-k guard remains active. Compare `native_both_opt` with `native_both` using `vs_unoptimized`, and with `native_dense_opt` using `vs_optimized_dense`. Use 20 blocks of 500 samples to time all 10,000 test images with the ten candidate paths.
