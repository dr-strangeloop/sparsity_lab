"""Reproducible activation study with one record per completed training case."""

import argparse
import hashlib
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

for variable in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import torch
import torch.nn as nn
import torchvision
from threadpoolctl import threadpool_info, threadpool_limits
from torchvision import datasets

from sparsity_lab.experiment import (
    ExperimentConfig,
    ResearchNet,
    TopKSparse,
    check_training_batch,
    keep_count,
)
from sparsity_lab.records import atomic_write, case_id, digest, manifest, resume_runs, run_lock, save_json

DATASETS = {
    "mnist": (datasets.MNIST, 0.1307, 0.3081),
    "fashion": (datasets.FashionMNIST, 0.2860, 0.3530),
}


def dataset(name, root, train, download):
    cls = DATASETS[name][0]
    try:
        return cls(root=root, train=train, download=download)
    except (RuntimeError, OSError):
        if not download or name != "fashion":
            raise
        from torchvision.datasets.utils import download_and_extract_archive

        mirror = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
        for filename, checksum in cls.resources:
            download_and_extract_archive(
                mirror + filename, str(Path(root) / cls.__name__ / "raw"), filename=filename, md5=checksum
            )
        return cls(root=root, train=train, download=False)


def dataset_hashes(args):
    hashes = {}
    for name in args.datasets:
        h = hashlib.sha256()
        for train in [True] if args.validation_size else [True, False]:
            ds = dataset(name, args.data, train, not args.offline)
            for tensor in (ds.data, ds.targets):
                h.update(tensor.contiguous().numpy())
        hashes[name] = h.hexdigest()
    return hashes


def load(name, device, root="data", validation_size=0, download=True):
    """Validation uses a fixed holdout, independent of model seed, without reading test images."""
    _, mean, std = DATASETS[name]

    def split(train):
        ds = dataset(name, root, train, download)
        x = ((ds.data.float() / 255.0 - mean) / std).reshape(len(ds), -1)
        return x, ds.targets

    x, y = split(True)
    if validation_size:
        if not 0 < validation_size < len(x) - 1:
            raise ValueError("Invalid validation split size")
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(2026))
        val, train = order[:validation_size], order[validation_size:]
        result = x[train], y[train], x[val], y[val]
    else:
        result = x, y, *split(False)
    return tuple(t.to(device) for t in result)


def activation_layers(model):
    return [m for m in model.network if isinstance(m, (TopKSparse, nn.ReLU))]


@torch.no_grad()
def measure(model, x, y, batch=2000):
    """Accuracy and the fraction of neurons that fire in each hidden layer, over the whole test set."""
    if not len(x) or len(x) != len(y) or batch < 1:
        raise ValueError("Expected equal nonempty inputs and labels, and a positive batch size")
    acts = activation_layers(model)
    counts = torch.zeros(len(acts) + 1, device=x.device, dtype=torch.long)
    modes = [(m, m.training) for m in model.modules()]
    hooks = []

    def count(k, output):
        counts[k] += (output > 0).sum()

    try:
        model.eval()
        for k, act in enumerate(acts):
            hooks.append(act.register_forward_hook(lambda m, i, o, k=k: count(k, o)))
        for s in range(0, len(x), batch):
            logits = model(x[s : s + batch])
            counts[-1] += (logits.argmax(1) == y[s : s + batch]).sum()
    finally:
        for hook in hooks:
            hook.remove()
        for module, training in modes:
            module.training = training
    *fired, correct = counts.tolist()
    return correct / len(x), [n / (len(x) * w) for n, w in zip(fired, model.config.hidden_dims, strict=True)]


def effective_macs(cfg, layer_active):
    """MACs per sample if zero activations are skipped. The first layer sees pixels, which are dense."""
    if len(layer_active) != len(cfg.hidden_dims) or any(not 0 <= a <= 1 for a in layer_active):
        raise ValueError("Expected one activity fraction per hidden layer")
    dims = [cfg.input_dim, *cfg.hidden_dims, cfg.output_dim]
    dense = sum(dims[i] * dims[i + 1] for i in range(len(dims) - 1))
    active_in = [1.0, *layer_active]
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
                b = (
                    b - bn.running_mean.detach().cpu().double().numpy()
                ) * g + bn.bias.detach().cpu().double().numpy()
            layers.append((np.ascontiguousarray(W.astype(np.float32)), b.astype(np.float32)))
        i += 1
    return layers


def make_act(sparsity):
    keep_count(1, sparsity)

    def relu(h):
        return np.maximum(h, 0)

    def topk(h):
        h = np.maximum(h, 0)
        k = keep_count(h.shape[-1], sparsity)
        idx = np.argsort(-h, axis=-1, kind="stable")[..., :k]
        out = np.zeros_like(h)
        if h.ndim == 1:
            out[idx] = h[idx]
            return out
        np.put_along_axis(out, idx, np.take_along_axis(h, idx, axis=-1), axis=-1)
        return out

    return relu if sparsity >= 1.0 else topk


def numpy_inference(layers, sparsity, sparse_aware):
    """Build a batch-one folded forward pass, with optional nonzero row gathering."""
    act = make_act(sparsity)

    def dense(x):
        h = x
        for W, b in layers[:-1]:
            h = act(W @ h + b)
        W, b = layers[-1]
        return W @ h + b

    # Sparse-aware: keep each weight matrix transposed so the rows for the neurons that fired are contiguous, and
    # multiply only those rows. The first layer reads pixels, which are dense, so it stays a normal matmul.
    if not sparse_aware:
        return dense
    WT = [None] + [np.ascontiguousarray(W.T) for W, _ in layers[1:]]

    def sparse(x):
        h = act(layers[0][0] @ x + layers[0][1])
        for k in range(1, len(layers)):
            idx = np.flatnonzero(h)
            z = h[idx] @ WT[k][idx] + layers[k][1]
            h = act(z) if k < len(layers) - 1 else z
        return h

    return sparse


def with_columns(fn, columns):
    if columns is None:
        return fn
    indices = np.asarray(columns, dtype=np.intp)
    return lambda x: fn(x[indices])


def latency_us(layers, sparsity, xs, sparse_aware, repeats=3, columns=None):
    """Median microseconds per sample at batch size 1 on one CPU thread."""
    if not len(xs) or repeats < 1:
        raise ValueError("Timing needs samples and repeats")
    f = with_columns(numpy_inference(layers, sparsity, sparse_aware), columns)
    for x in xs[:50]:
        f(x)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        for x in xs:
            f(x)
        times.append((time.perf_counter() - t) / len(xs) * 1e6)
    return float(np.median(times))


def compact_inputs(data, count):
    """Physically remove low-variance input columns using only the training split."""
    x, y, evaluation, labels = data
    if count == x.shape[1]:
        return data, None
    if not 1 <= count < x.shape[1]:
        raise ValueError("Invalid number of input features")
    rank = x.var(dim=0, correction=0).argsort(descending=True, stable=True)
    indices = rank[:count].sort().values
    return (x.index_select(1, indices), y, evaluation.index_select(1, indices), labels), indices.tolist()


def training_step(model, opt, crit, x, y, cfg):
    """Capture after three real updates. Partial batches always use the eager path."""
    graph = None
    static_idx = None
    captured_loss = None
    warmups = 0

    def eager(idx):
        opt.zero_grad(set_to_none=True)
        loss = crit(model(x[idx]), y[idx])
        loss.backward()
        opt.step()
        return loss.detach()

    def step(idx):
        nonlocal graph, static_idx, captured_loss, warmups
        if len(idx) != cfg.batch_size:
            return eager(idx)
        if warmups < 3:
            warmups += 1
            return eager(idx)
        if graph is None:
            static_idx = idx.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured_loss = eager(static_idx)
        else:
            static_idx.copy_(idx)
        graph.replay()
        return captured_loss.clone()

    return step if cfg.train_graph else eager


class TrainingTopK(TopKSparse):
    """Select slots on CUDA while leaving differentiation and evaluation to PyTorch."""

    def forward(self, x):
        if not self.training or not torch.is_grad_enabled():
            return super().forward(x)
        from sparsity_lab.spark_kernels import positive_mask

        mask = positive_mask(x.detach(), keep_count(x.shape[-1], self.sparsity))
        return torch.where(mask, x, 0.0)


def train_one(name, data, cfg, device, *, train_triton=False):
    torch.manual_seed(cfg.seed)
    xtr, ytr, xte, yte = data
    check_training_batch(len(xtr), cfg.batch_size)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    model = ResearchNet(cfg).to(device)
    if train_triton and cfg.sparsity < 1:
        if device != "cuda" or max(cfg.hidden_dims) > 4096:
            raise ValueError("Training with Triton requires CUDA and widths up to 4096")
        for i, module in enumerate(model.network):
            if isinstance(module, TopKSparse):
                model.network[i] = TrainingTopK(module.sparsity)
    fused = cfg.train_graph or cfg.fused_adam
    if fused and device != "cuda":
        raise ValueError("Fused training requires CUDA")
    # Tensor learning rate keeps scheduler updates visible to captured optimizer kernels.
    lr = torch.tensor(cfg.lr, device=device) if fused else cfg.lr
    opt = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=cfg.weight_decay,
        capturable=fused,
        fused=True if fused else None,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    step = training_step(model, opt, crit, xtr, ytr, cfg)
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    curve = []
    start = time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        losses = []
        perm = torch.randperm(len(xtr), generator=g).to(device)
        for idx in perm.split(cfg.batch_size):
            losses.append(step(idx))
        sched.step()
        if cfg.train_graph and opt.param_groups[0]["lr"] is not lr:
            raise RuntimeError("Scheduler replaced the captured learning-rate tensor")
        model.eval()
        if epoch == cfg.epochs - 1:
            acc, active = measure(model, xte, yte)
        else:
            with torch.no_grad():
                correct = sum(
                    (model(x).argmax(1) == y).sum()
                    for x, y in zip(xte.split(2000), yte.split(2000), strict=True)
                )
                acc = correct.item() / len(xte)
        curve.append(acc)
        if not torch.stack(losses).isfinite().all().item():
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1}")
    elapsed = time.perf_counter() - start
    dense, eff = effective_macs(cfg, active)
    return model, {
        "dataset": name,
        "sparsity": cfg.sparsity,
        "seed": cfg.seed,
        "final_acc": acc,
        "curve": curve,
        "layer_active": active,
        "dense_macs": dense,
        "effective_macs": eff,
        "train_eval_seconds": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "train_samples": len(xtr),
        "evaluation_samples": len(xte),
    }


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3, help="Number of adjacent model seeds")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument(
        "--sparsity",
        nargs="+",
        type=float,
        default=[1.0, 0.5, 0.3, 0.2, 0.1, 0.05],
        help="Fractions to KEEP in (0,1], with 1 for ReLU",
    )
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--hidden-dims", nargs="+", type=int, default=[256, 256, 128])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument(
        "--input-features",
        type=int,
        default=784,
        help="Keep the highest-variance training pixels in the first layer",
    )
    ap.add_argument("--train-graph", action="store_true", help="Use a captured CUDA step with fused Adam")
    ap.add_argument(
        "--train-triton", action="store_true", help="Fuse top-k mask selection during CUDA training only"
    )
    ap.add_argument("--fused-adam", action="store_true", help="Use fused Adam without requiring graph replay")
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument(
        "--validation-size",
        type=int,
        default=0,
        help="Hold out this many training images instead of evaluating on the test set",
    )
    ap.add_argument("--out", type=Path, default=Path("runs/study.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--checkpoints", action="store_true", help="Save weights beside the result for benchmarking"
    )
    ap.add_argument("--cpu-latency", action=argparse.BooleanOptionalAction, default=True)
    return ap


def configuration(args):
    if args.seeds < 1 or args.seed_start < 0 or not 0 <= args.validation_size < 59999:
        raise ValueError("Invalid seeds or validation size")
    if args.out.suffix.lower() != ".json":
        raise ValueError("--out must be a .json path")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.sparsity)) != len(args.sparsity):
        raise ValueError("Dataset names and fractions must be unique")
    for f in args.sparsity:
        keep_count(1, f)
    cfg = ExperimentConfig(
        hidden_dims=args.hidden_dims,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout=args.dropout,
    )
    check_training_batch(60000 - args.validation_size, args.batch_size)
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    device = next(k for k, v in available.items() if v) if args.device == "auto" else args.device
    if not available[device]:
        raise ValueError(f"Requested {device} is unavailable")
    if not 1 <= args.input_features <= 784:
        raise ValueError("Expected 1 to 784 input features")
    if (args.train_graph or args.fused_adam) and device != "cuda":
        raise ValueError("Fused training requires CUDA")
    source = hashlib.sha256()
    triton_version = None
    if args.train_triton and min(args.sparsity) < 1:
        if device != "cuda" or max(cfg.hidden_dims) > 4096:
            raise ValueError("Training with Triton requires CUDA and widths up to 4096")
        try:
            import triton
        except ImportError as error:
            raise ValueError("Install Triton or omit --train-triton") from error
        triton_version = triton.__version__
        source.update(Path(__file__).with_name("spark_kernels.py").read_bytes())
    for name in ("study.py", "experiment.py", "records.py"):
        source.update(Path(__file__).with_name(name).read_bytes())
    return {
        "datasets": args.datasets,
        "sparsity": args.sparsity,
        "seed_ids": list(range(args.seed_start, args.seed_start + args.seeds)),
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "hidden_dims": cfg.hidden_dims,
        "input_features": args.input_features,
        "train_graph": args.train_graph,
        "train_triton": args.train_triton,
        "triton": triton_version,
        "optimizer": "fused Adam" if args.train_graph or args.fused_adam else "Adam",
        "lr": cfg.lr,
        "dropout": cfg.dropout,
        "weight_decay": cfg.weight_decay,
        "validation_size": args.validation_size,
        "split_seed": 2026 if args.validation_size else None,
        "evaluation": "validation" if args.validation_size else "test",
        "checkpoints": args.checkpoints,
        "cpu_latency": args.cpu_latency,
        "source_sha256": source.hexdigest(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "cpu": platform.machine(),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "cuda": torch.version.cuda,
        "precision": "float32",
        "selection": "stable-index",
    }


def run(args):
    meta = configuration(args)
    device, out = meta["device"], args.out
    torch.set_float32_matmul_precision("highest")
    with run_lock(out), threadpool_limits(limits=1, user_api="blas"):
        if out.exists() and not args.resume:
            raise FileExistsError(f"{out} exists. Choose another --out or pass --resume")
        meta["blas"] = [
            {k: lib.get(k) for k in ("internal_api", "version", "num_threads", "architecture")}
            for lib in threadpool_info()
            if lib["user_api"] == "blas"
        ]
        meta["dataset_sha256"] = dataset_hashes(args)
        runs = resume_runs(out, meta, args.resume)
        done = {(r["dataset"], r["sparsity"], r["seed"]) for r in runs}
        if not out.exists():
            save_json(out, manifest(meta, runs))
        for name in args.datasets:
            cases = [(f, s) for f in args.sparsity for s in meta["seed_ids"] if (name, f, s) not in done]
            if not cases:
                continue
            data = load(name, device, args.data, args.validation_size, not args.offline)
            compact, columns = compact_inputs(data, args.input_features)
            for fraction, seed in cases:
                key = case_id(name, fraction, seed)
                cfg = ExperimentConfig(
                    input_dim=args.input_features,
                    train_graph=args.train_graph,
                    fused_adam=args.fused_adam or args.train_graph,
                    hidden_dims=args.hidden_dims,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    dropout=args.dropout,
                    sparsity=fraction,
                    seed=seed,
                    model_name=key,
                )
                model, row = train_one(name, compact, cfg, device, train_triton=args.train_triton)
                row["columns"] = columns
                row["full_input_dense_macs"] = row["dense_macs"] + (784 - cfg.input_dim) * cfg.hidden_dims[0]
                if args.checkpoints:
                    path = out.parent / (out.name + ".weights") / (key + ".pt")
                    payload = {"config": asdict(cfg), "state": model.state_dict(), "columns": columns}
                    atomic_write(path, lambda file, payload=payload: torch.save(payload, file))
                    row["weights_sha256"] = digest(path)
                    del payload
                if args.cpu_latency:
                    layers = fold(model)
                    xs = data[2][:2000].cpu().numpy()
                    row["latency_us"] = {
                        "dense": latency_us(layers, fraction, xs, False, columns=columns),
                        "sparse_aware": latency_us(layers, fraction, xs, True, columns=columns),
                    }
                del model
                runs.append(row)
                save_json(out, manifest(meta, runs))
                print(
                    f"{key} accuracy={row['final_acc']:.4f} "
                    f"modeled_MACs={row['effective_macs'] / row['dense_macs']:.3f} "
                    f"train+eval={row['train_eval_seconds']:.2f}s",
                    flush=True,
                )
            del data, compact
        return manifest(meta, runs)


def main(argv=None):
    ap = parser()
    try:
        result = run(ap.parse_args(argv))
    except (ValueError, FileExistsError) as error:
        ap.error(str(error))
    print(f"Complete: {len(result['runs'])} cases")


if __name__ == "__main__":
    main()
