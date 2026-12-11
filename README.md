# Sparsity Lab

**When does skipping zeros actually make a neural network faster?** Sparsity Lab trains small image classifiers, measures which neurons fire, and times alternative implementations on the same weights. The first clear win on DGX Spark came from skipping black pixels and inactive hidden units together. It worked even with ordinary ReLU.

## What the Spark measured

Median batch-one latency in microseconds per image on the GB10. Each row compares the same model, weights and inputs. CPU runs used one pinned thread. GPU wall time includes the round trip from host input to host logits.

| Dataset and path | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| MNIST · native CPU ReLU | 40.30 | 20.05 | 2.01× |
| Fashion-MNIST · native CPU ReLU | 41.94 | 30.10 | 1.39× |
| MNIST · native CPU top 30% | 48.27 | 26.22 | 1.84× |
| MNIST · CUDA top 30% | 495.2 | 208.5 | 2.38× |

The CPU baseline is the C++ extension’s own dense loop. For context, single-threaded NumPy ReLU took 47.26 µs on MNIST and 46.93 µs on Fashion-MNIST. Skipping background pixels and hidden zeros sped up both ReLU and top 30% on MNIST. ReLU remained faster at 20.05 µs versus 26.22 µs.

CUDA switches from stable PyTorch selection to folded BatchNorm and a fused Triton selector. The latter still uses dense linear layers. At batch one, folded ReLU on CUDA took **134.5 µs**, faster than the optimized top-30% path. Batch size changes the ranking.

### How much accuracy does sparsity cost?

The [reference study](results/spark/reference.json) uses 784 → 256 → 256 → 128 → 10 layers, 20 epochs and three paired seeds per setting. Values are mean final test accuracy. The MAC column estimates multiply-accumulates relative to a fully dense network of the same shape, assuming hidden zeros can be skipped.

| Hidden activation | MNIST | Fashion-MNIST | MNIST MACs with hidden zeros skipped |
|---|---:|---:|---:|
| ReLU | 98.70% | 90.39% | 78.64% |
| Top 30% | 98.70% | 90.24% | 76.49% |
| Top 10% | 98.26% | 89.15% | 70.07% |
| Top 5% | 97.71% | 88.03% | 68.39% |

The first layer alone accounts for 200,704 of 300,288 dense MACs. The hidden-only MAC model counts every first-layer multiply even at 10% kept. The native CPU path accounts for image normalization by precomputing the contribution of a black background, then visiting only pixels that differ from it. No energy use was measured.

[See the full tables, uncertainty, parity exclusions and timing protocol](results/spark/README.md). A [separate validation screen](results/spark/validation.json) compares 21 settings at different widths and input sizes on held-out training images. The explorer lets you choose a shared ReLU control or a ReLU control with matching widths.

## Open the explorer

Use Python 3.11 or newer on Linux or macOS. On a CUDA machine, follow the [Spark installation instructions](docs/reproduce.md#environment) to install the CUDA wheels in the virtual environment before installing this project. For a CPU setup, run these commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[dashboard]"
sparsity-explorer
```

The installed explorer opens the measured Spark study without downloading data. Select a report in the sidebar, open your own JSON, or export a filtered table. The MAC calculator is a simulation. The Train view starts a real study on the machine running Streamlit. Keep it private on a shared machine.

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

## Develop

```sh
python -m pip install ".[dashboard,dev]"
python -m pytest -q --cov=sparsity_lab
ruff check .
ruff format --check .
python -m build
```

The full suite needs CUDA, Triton and the optional native module. Tests for unavailable backends skip. Source-checkout entry points `python study.py`, `python benchmark.py`, `streamlit run sparsity_app.py` and the legacy `python experiment.py` remain available.
