# sparsity_lab

**Do sparse neural networks actually save compute?** Sparse activation (letting only the top k% of neurons fire) is
often pitched as a way to make networks cheaper. This project tests that claim by measuring it.

## Findings (v2, `study.py`)

36 training runs: 6 activation settings × 3 seeds × 2 datasets (MNIST and Fashion-MNIST), 20 epochs each.

| Setting | MNIST accuracy | Fashion-MNIST accuracy | Neurons firing (MNIST) | Measured compute | v1 estimate | Dense code | Skip-zeros code |
|---|---|---|---|---|---|---|---|
| ReLU | 98.65 ± 0.06% | 90.30 ± 0.03% | 38.2% | 78.7% | 100% | 9.0 µs | 22.9 µs |
| Top 50% | 98.65 ± 0.10% | 90.36 ± 0.10% | 36.6% | 78.6% | 50.2% | 17.8 µs | 31.3 µs |
| Top 30% | 98.66 ± 0.09% | 90.34 ± 0.11% | 28.9% | 76.5% | 30.3% | 19.4 µs | 31.0 µs |
| Top 20% | 98.59 ± 0.09% | 90.06 ± 0.18% | 19.8% | 73.4% | 20.3% | 19.6 µs | 29.7 µs |
| Top 10% | 98.24 ± 0.08% | 89.15 ± 0.20% | 9.6% | 70.1% | 10.4% | 20.8 µs | 26.3 µs |
| Top 5% | 97.70 ± 0.03% | 88.15 ± 0.13% | 4.7% | 68.4% | 5.4% | 19.4 µs | 24.9 µs |

*Compute is multiplies per image if zero activations are skipped, as a fraction of a fully dense network. Times are the
median per image at batch size 1 on one Apple Silicon CPU thread, MNIST models.*

1. **Accuracy holds down to top-30%.** It matches plain ReLU within noise. Below 20% it slips, and the harder dataset
   slips first (−2.15 points on Fashion-MNIST at top-5%).
2. **The v1 compute estimate was off by up to 13×.** v1 scaled every layer's FLOPs by the sparsity setting. But a ReLU
   network is already sparse (about 62% of its activations are zero, so top-50% barely changes anything), and the first
   layer reads 784 dense pixels while doing 67% of all the multiplies. Activation sparsity can only shrink the other
   third. At top-10%, v1 said 10% of the compute; the measurement is 70%.
3. **On a CPU, fewer multiplies did not mean faster.** Dense ReLU was fastest. Choosing the top-k neurons roughly
   doubles inference time, and code that multiplies only the weights for neurons that fired is slower still, because
   gathering scattered weights costs more than the multiplies it saves at this size.

**What would make sparsity pay off:** sparsity where the work is (the first layer: sparse inputs or pruned weights),
and hardware or kernels that skip zeros cheaply. Wider layers would also shift the balance; that is the next experiment.

## Run it

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python study.py                 # full study, ~11 min on an M-series Mac; writes results/study.json and .log
.venv/bin/python study.py --epochs 1 --seeds 1 --sparsity 1.0 0.1 --datasets mnist --out results/smoke.json
```

`study.py` reuses the model from `experiment.py`; the only difference between models is the activation (ReLU, or top-k).
It measures accuracy over several seeds, the fraction of neurons that actually fire in each layer, effective
multiplies per image, and real CPU latency for a dense implementation and a sparse-aware one (BatchNorm folded in).

## Files

| File | What it is |
|---|---|
| `study.py` | v2: the measured study (multiple seeds, two datasets, measured activity, compute and latency) |
| `results/study.json`, `results/study.log` | v2 results: per-run curves and a per-setting summary |
| `experiment.py` | v1: single seed on MNIST, with energy estimated from the sparsity setting |
| `experiment_results.json` | v1 results |
| `sparsity_app.py` | Streamlit explorer for the v1 run (`streamlit run sparsity_app.py`); its energy numbers use v1's estimate |
