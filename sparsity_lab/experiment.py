"""Shared model and archived v1 experiment.

The v1 energy figures are simulations based on a historical approximation.
Use sparsity_lab.study and sparsity_lab.benchmark for current results.
"""

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sparsity_lab.records import run_lock, save_json

# ─── Reproducibility — CRITICAL for controlled experiment ─────────────────────
SEED = 42


# ─── Config ───────────────────────────────────────────────────────────────────


@dataclass
class ExperimentConfig:
    # Architecture — IDENTICAL for both models
    input_dim: int = 784  # MNIST 28x28
    hidden_dims: list[int] | None = None
    output_dim: int = 10
    # Training — IDENTICAL for both models
    epochs: int = 50
    batch_size: int = 128
    lr: float = 0.001
    weight_decay: float = 1e-4
    # ONE variable that changes
    sparsity: float = 1.0  # fraction to keep, 0 accepted only as a legacy ReLU alias
    model_name: str = "standard"
    # Energy simulation
    ops_per_multiply: float = 1.0  # relative FLOPs cost
    dropout: float = 0.2
    seed: int = SEED
    train_graph: bool = False
    fused_adam: bool = False

    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [256, 256, 128]
        if self.sparsity == 0:
            self.sparsity = 1.0
        keep_count(1, self.sparsity)
        if not self.hidden_dims or any(
            type(w) is not int or w < 1 for w in (self.input_dim, *self.hidden_dims, self.output_dim)
        ):
            raise ValueError("Layer widths must be positive")
        if self.batch_size < 2 or self.epochs < 1 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid batch size, epoch count or dropout")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("Learning rate must be positive and finite")


def keep_count(width: int, fraction: float) -> int:
    """Floor the requested count, keeping at least one slot for a positive value."""
    if type(width) is not int or width < 1 or isinstance(fraction, bool) or not 0 < fraction <= 1:
        raise ValueError("Expected positive width and keep fraction in (0, 1]")
    return max(1, math.floor(math.nextafter(width * fraction, math.inf)))


# ─── Sparse Activation Layer ──────────────────────────────────────────────────


class TopKSparse(nn.Module):
    """
    Keep up to k positive finite inputs on the last axis. Lower indices win ties.
    Inputs must be finite. Check numerical health outside the timed forward pass.
    """

    def __init__(self, sparsity: float = 0.3):
        super().__init__()
        keep_count(1, sparsity)
        self.sparsity = sparsity  # fraction of neurons ACTIVE (top-k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = keep_count(x.shape[-1], self.sparsity)
        x = F.relu(x)
        if k == x.shape[-1]:
            return x
        indices = x.argsort(dim=-1, descending=True, stable=True)[..., :k]
        return torch.zeros_like(x).scatter_(-1, indices, x.gather(-1, indices))

    def extra_repr(self):
        return f"sparsity={self.sparsity} (top {self.sparsity * 100:.0f}% active)"


# ─── Neural Network Architecture ──────────────────────────────────────────────


class ResearchNet(nn.Module):
    """
    Identical architecture for both models.
    Only difference: activation function (ReLU vs TopKSparse).
    """

    def __init__(self, config: ExperimentConfig):
        super().__init__()
        self.config = config
        self.activation_counts = []  # Track sparsity during inference

        layers = []
        in_dim = config.input_dim

        for hidden_dim in config.hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))

            # THE ONE VARIABLE: activation function
            if config.sparsity < 1.0 and config.sparsity > 0.0:
                layers.append(TopKSparse(sparsity=config.sparsity))
            else:
                layers.append(nn.ReLU(inplace=True))

            layers.append(nn.Dropout(config.dropout))
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, config.output_dim))
        self.network = nn.Sequential(*layers)

        # Xavier init — identical for both
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        return self.network(x)

    def count_active_neurons(self, x: torch.Tensor) -> float:
        """Measure actual sparsity during a forward pass."""
        x = x.flatten(1)
        total_neurons = 0
        active_neurons = 0

        hook_outputs = []
        hooks = []

        def make_hook(layer_idx):
            def hook(module, input, output):
                hook_outputs.append(output.detach())

            return hook

        # Register hooks on activation layers
        for module in self.network:
            if isinstance(module, (TopKSparse, nn.ReLU)):
                hooks.append(module.register_forward_hook(make_hook(len(hooks))))

        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            with torch.no_grad():
                self.network(x)
        finally:
            for h in hooks:
                h.remove()
            for module, training in modes:
                module.training = training

        for out in hook_outputs:
            total_neurons += out.numel()
            active_neurons += (out > 0).sum().item()

        return active_neurons / total_neurons if total_neurons > 0 else 0.0

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def estimate_flops(self, active_fraction: float = 1.0) -> int:
        """Estimate FLOPs per forward pass, accounting for sparsity."""
        flops = 0
        in_dim = self.config.input_dim
        for hidden_dim in self.config.hidden_dims:
            # Each linear layer: 2 * in * out FLOPs (multiply + add)
            flops += 2 * in_dim * hidden_dim * active_fraction
            in_dim = hidden_dim
        flops += 2 * in_dim * self.config.output_dim
        return int(flops)


# ─── Energy Simulation ────────────────────────────────────────────────────────


class EnergySimulator:
    """
    Simulates energy consumption based on active neuron count.
    Based on: active multiply-accumulate ops ∝ energy usage.

    Reference: Sparse networks use ~sparsity% of energy vs dense.
    This is a simplified model — real hardware varies.
    """

    JOULES_PER_FLOP = 1e-12  # ~1 pJ per FLOP (rough estimate, modern GPU)

    def __init__(self):
        self.total_flops = 0.0
        self.total_energy_j = 0.0

    def log_forward_pass(self, flops: int, batch_size: int = 1):
        self.total_flops += flops * batch_size
        self.total_energy_j += flops * batch_size * self.JOULES_PER_FLOP

    @property
    def total_energy_uj(self):
        return self.total_energy_j * 1e6  # Convert to microjoules

    def reset(self):
        self.total_flops = 0.0
        self.total_energy_j = 0.0


# ─── Data Loading ─────────────────────────────────────────────────────────────


def get_dataloaders(batch_size: int = 128, seed: int = SEED) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

    train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)

    check_training_batch(len(train_ds), batch_size)
    # Fixed seed for identical data order — controlled experiment
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=0, pin_memory=False
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader


def check_training_batch(size: int, batch_size: int) -> None:
    """Reject singleton batches instead of silently dropping training examples."""
    if size < 2 or batch_size < 2 or size % batch_size == 1:
        raise ValueError("BatchNorm requires at least two samples in every training batch")


# ─── Training & Evaluation ────────────────────────────────────────────────────


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    epoch_time_s: float
    energy_uj: float
    actual_sparsity: float  # measured, not set
    flops: int


def train_epoch(
    model: ResearchNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    energy_sim: EnergySimulator,
    device: str,
) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        # Log energy
        active_frac = model.config.sparsity if model.config.sparsity > 0 else 1.0
        flops = model.estimate_flops(active_fraction=active_frac)
        energy_sim.log_forward_pass(flops, batch_size=images.size(0))

        total_loss += loss.detach() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum()
        total += labels.size(0)

    if not total:
        raise ValueError("Empty training data")
    return total_loss.item() / total, correct.item() / total


@torch.no_grad()
def evaluate(
    model: ResearchNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    fired = torch.zeros((), dtype=torch.long, device=device)

    def count(module, inputs, output):
        fired.add_((output > 0).sum())

    hooks = [m.register_forward_hook(count) for m in model.network if isinstance(m, (TopKSparse, nn.ReLU))]
    try:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels) * labels.size(0)
            correct += (logits.argmax(1) == labels).sum()
            total += labels.size(0)
    finally:
        for hook in hooks:
            hook.remove()
    if not total:
        raise ValueError("Empty evaluation data")
    active = fired.item() / (total * sum(model.config.hidden_dims))
    return total_loss.item() / total, correct.item() / total, active


# ─── Full Experiment Runner ────────────────────────────────────────────────────


def run_experiment(config: ExperimentConfig, device: str = "cpu") -> list[EpochMetrics]:
    print(f"\n{'=' * 60}")
    print(f"  Running: {config.model_name.upper()}")
    print(f"  Keep fraction: {config.sparsity} (1.0 uses ReLU)")
    print(f"  Device: {device}")
    print(f"{'=' * 60}")

    torch.manual_seed(config.seed)
    model = ResearchNet(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    energy_sim = EnergySimulator()

    train_loader, test_loader = get_dataloaders(config.batch_size, config.seed)

    print(f"  Parameters: {model.count_parameters():,}")
    print(f"  Est. FLOPs/pass: {model.estimate_flops():,}")

    metrics_history = []
    epochs_to_90 = None

    for epoch in range(1, config.epochs + 1):
        energy_sim.reset()
        t0 = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, energy_sim, device)
        val_loss, val_acc, actual_sparsity = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        epoch_time = time.time() - t0
        active_frac = config.sparsity if config.sparsity > 0 else 1.0
        flops = model.estimate_flops(active_fraction=active_frac)

        m = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            epoch_time_s=epoch_time,
            energy_uj=energy_sim.total_energy_uj,
            actual_sparsity=actual_sparsity,
            flops=flops,
        )
        metrics_history.append(m)

        # Track epochs to 90%
        if epochs_to_90 is None and val_acc >= 0.90:
            epochs_to_90 = epoch
            print(f"  ⚡ 90% accuracy reached at epoch {epoch}!")

        print(
            f"  Epoch {epoch:03d}/{config.epochs} | "
            f"Val Acc={val_acc:.4f} | "
            f"Active={actual_sparsity:.2%} | "
            f"Simulated energy={energy_sim.total_energy_uj:.1f}μJ | "
            f"{epoch_time:.1f}s"
        )

    print(f"\n  Final Val Accuracy: {metrics_history[-1].val_acc:.4f}")
    print(f"  Epochs to 90%: {epochs_to_90 or 'Not reached'}")
    print(f"  Total simulated energy: {sum(m.energy_uj for m in metrics_history):.1f}μJ")

    return metrics_history


# ─── Main ─────────────────────────────────────────────────────────────────────


def run_full_study(
    sparsity_levels: list[float] | None = None,
    epochs: int = 50,
    out: Path = Path("results/experiment_results.json"),
):
    """Write the legacy schema only when every key can represent its requested fraction."""
    if sparsity_levels is None:
        sparsity_levels = [1.0, 0.5, 0.3, 0.2, 0.1]
    settings = {}
    for fraction in sparsity_levels:
        if fraction == 0:
            fraction = 1.0
        keep_count(1, fraction)
        percent = round(fraction * 100)
        if not math.isclose(percent / 100, fraction) or percent == 0:
            raise ValueError("Legacy files support only whole percentages. Use sparsity-study instead")
        name = "standard" if percent == 100 else f"sparse_{percent}pct"
        if name in settings:
            raise ValueError("Duplicate legacy setting")
        settings[name] = ExperimentConfig(sparsity=fraction, model_name=name, epochs=epochs)
    if not settings:
        raise ValueError("No settings supplied")
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    with run_lock(out):
        if out.exists():
            raise FileExistsError(f"{out} exists. Choose a new --out path")
        for name, config in settings.items():
            results[name] = [asdict(m) for m in run_experiment(config, device=device)]
        save_json(out, results)
    print(f"Saved legacy results to {out}")
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--sparsity",
        nargs="+",
        type=float,
        default=[1.0, 0.5, 0.3, 0.2, 0.1],
        help="Sparsity levels to test (1.0=standard, 0.3=top30%% active)",
    )
    parser.add_argument("--out", type=Path, default=Path("results/experiment_results.json"))
    args = parser.parse_args()
    run_full_study(sparsity_levels=args.sparsity, epochs=args.epochs, out=args.out)


if __name__ == "__main__":
    main()
