# Sparsity Lab

**When does skipping zeros actually make a neural network faster?** Sparsity Lab trains small image classifiers, measures which neurons fire, and times alternative implementations on the same weights. The first clear win on DGX Spark came from skipping black pixels and inactive hidden units together. It worked even with ordinary ReLU.

## What the Spark measured

Median batch-one latency in microseconds per image on the GB10. Each row compares the same model, weights and inputs. CPU runs used one pinned thread. GPU wall time includes the round trip from host input to host logits.

| Dataset and path | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| MNIST · native CPU ReLU | 35.95 | 12.27 | 2.93× |
| Fashion-MNIST · native CPU ReLU | 36.34 | 20.58 | 1.77× |
| MNIST · native CPU top 30% | 47.70 | 23.22 | 2.05× |
| MNIST · CUDA top 30%, fused selector | 495.2 | 208.5 | 2.38× |

The CPU comparison uses the optimized C++ dense loop and the same implementation skipping background and hidden zeros. The [MNIST](results/spark/bench-optimized-reference-mnist.json) and [Fashion-MNIST](results/spark/bench-optimized-reference-fashion.json) reports cover every test image on three seeds. ReLU remained faster than top 30% on MNIST at 12.27 versus 23.22 µs.

CUDA switches from stable PyTorch selection to folded BatchNorm and a fused Triton selector. The latter still uses dense linear layers. At batch one, folded ReLU on CUDA took **134.5 µs**, faster than the optimized top-30% path. Batch size changes the ranking.

On the wider 1024-unit MNIST model at batch 128 and 10% kept, [compact CUDA inference with fused normalization](results/spark/README.md#compact-cuda-inference-with-fused-normalization) reduced median batch time from **904 to 344 µs** and temporary allocation from **1,032 to 614 KiB** against fused dense selection. It passed the latency screen in 37 of 48 validation groups. Nine groups failed the logit check, so this path is opt-in.

### How much accuracy does sparsity cost?

The [reference study](results/spark/reference.json) uses 784 → 256 → 256 → 128 → 10 layers, 20 epochs and three paired seeds per setting. Values are mean final test accuracy. The MAC column estimates multiply-accumulates relative to a fully dense network of the same shape, assuming hidden zeros can be skipped.

| Hidden activation | MNIST | Fashion-MNIST | MNIST MACs with hidden zeros skipped |
|---|---:|---:|---:|
| ReLU | 98.70% | 90.39% | 78.64% |
| Top 30% | 98.70% | 90.24% | 76.49% |
| Top 10% | 98.26% | 89.15% | 70.07% |
| Top 5% | 97.71% | 88.03% | 68.39% |

The first layer alone accounts for 200,704 of 300,288 dense MACs. The hidden-only MAC model counts every first-layer multiply even at 10% kept. The native CPU path accounts for image normalization by precomputing the contribution of a black background, then visiting only pixels that differ from it. No energy use was measured.

[See the full tables, uncertainty, parity exclusions and timing protocol](results/spark/README.md). A [separate validation screen](results/spark/validation.json) compares 21 settings at different widths and input sizes on held-out training images. In [416 follow-up training runs](results/spark/replication.json) the lowest-work model within the accuracy margin kept 640 input pixels and 40% of hidden units. On [five fresh test seeds](results/spark/confirmation.json) it reached 98.702% and 90.258% with about 16% fewer modeled MACs than the reference ReLU. The wider 1024-unit ReLU had the highest accuracy at 98.910% and 91.020%. The explorer lets you switch between shared and same-shape controls.

In the [five-seed CPU comparison](results/spark/README.md#which-finalist-runs-fastest-on-cpu), the full-input 256-unit ReLU was fastest on every seed for both datasets. It took 12.35 µs on MNIST and 21.09 µs on Fashion-MNIST. The 640-pixel top-40% model took 20.14 and 30.86 µs respectively despite its lower modeled work.

### Faster training on Spark

On the 55,000-image training split, [fused Adam and CUDA graphs](results/spark/adam-replay.json) cut the 20-epoch MNIST top-30% training and validation loop from 20.66 to 7.10 seconds. Graph replay used about 64 MiB more peak allocation. A separate [Triton mask experiment](results/spark/README.md#exact-training-mask-ablation) produced byte-identical checkpoints in all 48 matched pairs, with median speedups from 1.13× to 1.35× over graph training with stable sort. Both options are explicit flags.

## Open the explorer

Use Python 3.11 or newer on Linux or macOS. On a CUDA machine, follow the [Spark installation instructions](docs/reproduce.md#environment) to install the CUDA wheels in the virtual environment before installing this project. For a CPU setup, run these commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[dashboard]"
sparsity-explorer
```

The installed explorer opens the measured Spark study without downloading data. Select a report in the sidebar, open your own JSON, or export a filtered table. The MAC calculator is a simulation. The Train view starts a real study on the machine running Streamlit. The launcher uses loopback unless an explicit `--server.address` or `STREAMLIT_SERVER_ADDRESS` overrides it. This takes precedence over the Streamlit configuration file. For remote use, run `ssh -L 8501:127.0.0.1:8501 user@spark-host` from your computer, start `sparsity-explorer --server.headless=true` on Spark, and open `http://127.0.0.1:8501` locally. Keep the training interface private.

For core commands alone, install with `python -m pip install .`.

## Run a small experiment

The first run downloads the requested public data into `data/`. Use `--offline` for cached data. This smoke run reserves 5,000 training images for validation and saves the weights beside the JSON.

```sh
sparsity-study --device auto --datasets mnist --epochs 1 --seeds 1 \
  --sparsity 1 0.3 --validation-size 5000 --checkpoints --no-cpu-latency \
  --out runs/smoke.json
sparsity-bench --study runs/smoke.json --backend cpu --dataset mnist \
  --images 128 --warmup 5 --samples 10 --blocks 2 --out runs/smoke-cpu.json
```

These short runs check the pipeline. Use the [full reproduction guide](docs/reproduce.md) for performance comparisons, including the optional C++ extension, CUDA graphs, Triton, BF16 and paired seed reports.

- `--sparsity` specifies fractions to **keep**. A value of 1 means ordinary ReLU. Each top-k layer keeps at most the requested number of positive values, with at least one slot and lower indices winning ties. Inputs must be finite.
- `--validation-size 0` follows the historical protocol and evaluates the test set after each epoch. Use a training holdout for model choices. All reported accuracies use the last epoch.
- A study saves each finished case atomically. Repeat the exact command with `--resume` to continue. Configuration, code, environment and dataset fingerprints must match. Keep the `.json.weights/` directory beside the study. The bundled JSON reports are for analysis and contain no weights.
- Historical [Apple Silicon v2](results/study.json) and [single-seed v1](experiment_results.json) data remain available in the explorer. Their timing and simulation protocols differ from the Spark measurements.

## Predict one image on CPU

For raw 28×28 images, the installed API took **17.94 µs on MNIST and 26.54 µs on Fashion-MNIST** with the full-input width-256 ReLU. This includes input validation, normalization and output checks. See [the paired measurements](results/spark/README.md#raw-image-api) or choose **DGX Spark · confirmation** in the explorer to compare median and p95 latency against accuracy.

After the smoke run, install the optional extension with `python -m pip install ./native` from the same checkout. Load the model once and pass it raw grayscale pixels. This example uses an all-black image so it works without a dataset reader.

```python
import numpy as np
from sparsity_lab.native import load_predictor

predict = load_predictor("runs/smoke.json", dataset="mnist", seed=0, keep=1.0)
pixels = np.zeros((28, 28), dtype=np.uint8)
logits = predict(pixels)
print(int(logits.argmax()), predict.fallbacks)
```

Each call returns ten float32 logits. Use a trusted v3 study and keep its weights directory beside it. The loader checks the checkpoint hash, folds BatchNorm and builds one optimized network. It normalizes bytes and applies saved pixel selection automatically. For top-k models such as `keep=0.3`, close cutoffs trigger PyTorch recomputation. This guard is a heuristic. Check parity on your own inputs. The table above starts with normalized pixels and excludes raw image conversion and validation.

## Develop

```sh
python -m pip install ".[dashboard,dev]"
python -m pytest -q --cov=sparsity_lab
ruff check .
ruff format --check .
python -m build
```

The full suite needs CUDA, Triton and the optional native module. Tests for unavailable backends skip. Source-checkout entry points `python study.py`, `python benchmark.py`, `streamlit run sparsity_app.py` and the legacy `python experiment.py` remain available.
