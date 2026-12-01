"""
Sparsity study, v2: are sparse networks actually more efficient?

experiment.py (v1) estimated energy by scaling every layer's FLOPs by the sparsity setting. That overstates the
savings in two ways: the first layer's input (pixels) is never sparse, and a plain ReLU network is already sparse
(about 70% of its activations are zero), so "standard" was never the dense baseline v1 treated it as.

This study measures instead of assuming:
  1. Accuracy, mean ± std over several seeds, on MNIST and the harder Fashion-MNIST.
  2. The fraction of neurons that actually fire, per layer, for every model (ReLU included).
  3. Effective multiply-accumulates (MACs) per sample: what hardware that skips zero activations would do.
  4. Real CPU latency at batch size 1, for a normal dense implementation and a sparse-aware one that only
     multiplies the columns of each weight matrix whose input neuron fired.

The ONE variable is still the activation: ReLU (sparsity 1.0) or top-k (only the top k% of neurons may fire).
"""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")   # one CPU thread for the latency benchmark, so it is repeatable
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets

from experiment import ExperimentConfig, ResearchNet, TopKSparse

DATASETS = {
    "mnist": (datasets.MNIST, 0.1307, 0.3081),
    "fashion": (datasets.FashionMNIST, 0.2860, 0.3530),
}


def load(name, device):
    cls, mean, std = DATASETS[name]
    out = []
    for train in (True, False):
        ds = cls(root="data", train=train, download=True)
        x = ((ds.data.float() / 255.0 - mean) / std).reshape(len(ds), -1)
        out += [x.to(device), ds.targets.to(device)]
    return out


def activation_layers(model):
    return [m for m in model.network if isinstance(m, (TopKSparse, nn.ReLU))]


@torch.no_grad()
def measure(model, x, y, batch=2000):
    """Accuracy and the fraction of neurons that fire in each hidden layer, over the whole test set."""
    model.eval()
    acts = activation_layers(model)
    fired = [0.0] * len(acts)
    seen = 0
    correct = 0
    store = {}
    hooks = [a.register_forward_hook(lambda m, i, o, k=k: store.__setitem__(k, o)) for k, a in enumerate(acts)]
    for s in range(0, len(x), batch):
        xb, yb = x[s:s + batch], y[s:s + batch]
        correct += (model(xb).argmax(1) == yb).sum().item()
        for k in range(len(acts)):
            fired[k] += (store[k] > 0).float().mean(1).sum().item()
        seen += len(xb)
    for h in hooks:
        h.remove()
    return correct / len(x), [f / seen for f in fired]


def effective_macs(cfg, layer_active):
    """MACs per sample if zero activations are skipped. The first layer sees pixels, which are dense."""
    dims = [cfg.input_dim] + cfg.hidden_dims + [cfg.output_dim]
    dense = sum(dims[i] * dims[i + 1] for i in range(len(dims) - 1))
    active_in = [1.0] + layer_active
    eff = sum(dims[i] * active_in[i] * dims[i + 1] for i in range(len(dims) - 1))
    return dense, eff


def fold(model):
    """Inference weights with BatchNorm folded into each Linear, as numpy arrays."""
    mods = list(model.network)
    layers = []
    i = 0
    while i < len(mods):
        lin = mods[i]
        if isinstance(lin, nn.Linear):
            W = lin.weight.detach().cpu().double().numpy()
            b = lin.bias.detach().cpu().double().numpy()
            if i + 1 < len(mods) and isinstance(mods[i + 1], nn.BatchNorm1d):
                bn = mods[i + 1]
                g = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().cpu().double().numpy()
                W = W * g[:, None]
                b = (b - bn.running_mean.detach().cpu().double().numpy()) * g + bn.bias.detach().cpu().double().numpy()
            layers.append((np.ascontiguousarray(W.astype(np.float32)), b.astype(np.float32)))
        i += 1
    return layers


def make_act(sparsity):
    def relu(h):
        return np.maximum(h, 0)

    def topk(h):
        h = np.maximum(h, 0)
        k = max(1, int(h.shape[0] * sparsity))
        thr = np.partition(h, -k)[-k]
        return np.where(h >= thr, h, 0)

    return relu if sparsity >= 1.0 else topk


def latency_us(layers, sparsity, xs, sparse_aware, repeats=3):
    """Median microseconds per sample at batch size 1 on one CPU thread."""
    act = make_act(sparsity)

    def dense(x):
        h = x
        for W, b in layers[:-1]:
            h = act(W @ h + b)
        W, b = layers[-1]
        return W @ h + b

    # Sparse-aware: keep each weight matrix transposed so the rows for the neurons that fired are contiguous, and
    # multiply only those rows. The first layer reads pixels, which are dense, so it stays a normal matmul.
    WT = [np.ascontiguousarray(W.T) for W, _ in layers]

    def sparse(x):
        h = act(layers[0][0] @ x + layers[0][1])
        for k in range(1, len(layers)):
            idx = np.flatnonzero(h)
            z = h[idx] @ WT[k][idx] + layers[k][1]
            h = act(z) if k < len(layers) - 1 else z
        return h

    f = sparse if sparse_aware else dense
    for x in xs[:50]:
        f(x)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        for x in xs:
            f(x)
        times.append((time.perf_counter() - t) / len(xs) * 1e6)
    return float(np.median(times))


def train_one(name, data, sparsity, seed, epochs, device, log):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = ExperimentConfig(sparsity=sparsity, epochs=epochs, model_name=f"{name}-{sparsity}-{seed}")
    model = ResearchNet(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    xtr, ytr, xte, yte = data
    g = torch.Generator(device="cpu").manual_seed(seed)
    curve = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), generator=g).to(device)
        for s in range(0, len(xtr), cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        sched.step()
        acc, _ = measure(model, xte, yte)
        curve.append(round(acc, 5))
    acc, active = measure(model, xte, yte)
    dense, eff = effective_macs(cfg, active)
    log(f"{name:8s} sparsity={sparsity:<5} seed={seed} acc={acc:.4f} active={[round(a, 3) for a in active]} "
        f"effMACs={eff / dense:.3f} ({time.time() - t0:.0f}s)")
    return model, cfg, {"dataset": name, "sparsity": sparsity, "seed": seed, "final_acc": acc, "curve": curve,
                        "layer_active": active, "dense_macs": dense, "effective_macs": eff}


def summarize(runs):
    out = {}
    for r in runs:
        out.setdefault(r["dataset"], {}).setdefault(str(r["sparsity"]), []).append(r)
    summary = {}
    for ds, by in out.items():
        summary[ds] = {}
        for sp, rs in by.items():
            accs = np.array([r["final_acc"] for r in rs])
            curves = np.array([r["curve"] for r in rs])
            eff = np.array([r["effective_macs"] / r["dense_macs"] for r in rs])
            active = np.array([r["layer_active"] for r in rs]).mean(0)
            lat = [r["latency_us"] for r in rs if "latency_us" in r]
            summary[ds][sp] = {
                "acc_mean": float(accs.mean()), "acc_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                "curve_mean": curves.mean(0).round(5).tolist(),
                "effective_mac_fraction": float(eff.mean()),
                "layer_active_mean": active.round(4).tolist(),
                "latency_us": lat[0] if lat else None,
                "seeds": len(rs),
            }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sparsity", nargs="+", type=float, default=[1.0, 0.5, 0.3, 0.2, 0.1, 0.05])
    ap.add_argument("--datasets", nargs="+", default=["mnist", "fashion"])
    ap.add_argument("--out", default="results/study.json")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    Path(args.out).parent.mkdir(exist_ok=True)
    logf = open(Path(args.out).with_suffix(".log"), "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device={device} epochs={args.epochs} seeds={args.seeds} sparsity={args.sparsity}")
    runs = []
    for name in args.datasets:
        data = load(name, device)
        bench = data[2][:2000].cpu().numpy().astype(np.float32)
        for sp in args.sparsity:
            for seed in range(args.seeds):
                model, cfg, r = train_one(name, data, sp, seed, args.epochs, device, log)
                if seed == 0:
                    layers = fold(model.cpu())
                    r["latency_us"] = {
                        "dense": latency_us(layers, sp, bench, sparse_aware=False),
                        "sparse_aware": latency_us(layers, sp, bench, sparse_aware=True),
                    }
                    log(f"         latency/sample  dense={r['latency_us']['dense']:.1f}us  "
                        f"sparse-aware={r['latency_us']['sparse_aware']:.1f}us")
                runs.append(r)
                json.dump({"meta": vars(args) | {"device": device, "cpu": platform.processor() or platform.machine(),
                                                 "torch": torch.__version__, "hidden_dims": cfg.hidden_dims},
                           "summary": summarize(runs), "runs": runs}, open(args.out, "w"), indent=1)
    log(f"saved {args.out}")


if __name__ == "__main__":
    main()
