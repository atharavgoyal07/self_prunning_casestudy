"""
Self-Pruning Neural Network for CIFAR-10 Classification
========================================================

This script implements a feed-forward neural network that learns to prune itself
during training. Each weight is associated with a learnable "gate" parameter that
controls whether the weight is active or pruned. An L1 sparsity penalty on the
gate values encourages the network to zero-out unnecessary connections.

Key components:
  1. PrunableLinear  – A custom linear layer with learnable gate parameters.
  2. SelfPruningNet  – A feed-forward classifier built entirely from PrunableLinear layers.
  3. Training loop   – Combines cross-entropy loss with an L1 sparsity penalty.
  4. Evaluation       – Reports accuracy, sparsity, and visualises gate distributions.

Author : AI Engineer Case Study
Dataset: CIFAR-10 (via torchvision)
"""

import os
import sys
import math
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # non-interactive backend for saving figures
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR     = "./data"
NUM_EPOCHS   = 25
BATCH_SIZE   = 128
LEARNING_RATE = 1e-3
GATE_LR       = 3e-3             # moderately higher LR for gate_scores
PRUNE_THRESHOLD = 1e-2           # gate values below this are considered "pruned"
LAMBDAS      = [1e-4, 5e-4, 1e-3]   # low / medium / high sparsity penalty

# ──────────────────────────────────────────────────────────────
# Part 1: The PrunableLinear Layer
# ──────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A fully-connected layer where every weight has an associated learnable
    *gate score*.  During the forward pass:

        gates         = sigmoid(gate_scores)      in (0, 1)
        pruned_weight = weight * gates   (element-wise)
        output        = input @ pruned_weight.T + bias

    Because both `weight` and `gate_scores` are registered as nn.Parameters,
    gradients flow through both during back-propagation.  The sigmoid ensures
    gates stay in (0, 1), and an L1 penalty on the gate values drives
    unimportant gates toward 0, effectively pruning the corresponding weights.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight and bias parameters
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.empty(out_features))

        # Gate scores – same shape as weight; these are learned alongside weights
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        # Initialise parameters
        self._reset_parameters()

    def _reset_parameters(self):
        """Kaiming-uniform for weights; gate scores initialised so that
        sigmoid(gate_scores) ~ 1 at the start (i.e. no pruning initially)."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # bias init identical to nn.Linear
        fan_in = self.in_features
        bound  = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

        # Start gate_scores at 0 so sigmoid = 0.5 -> neutral starting point
        # This lets the L1 penalty drive unneeded gates to zero more easily
        nn.init.constant_(self.gate_scores, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: Convert gate_scores -> gates in (0, 1) via sigmoid
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: Element-wise multiply to get pruned weights
        pruned_weight = self.weight * gates

        # Step 3: Standard linear operation  y = x @ W^T + b
        return F.linear(x, pruned_weight, self.bias)

    def get_gate_values(self) -> torch.Tensor:
        """Return the current gate activations (detached) for analysis."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores).detach()

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, bias=True")


# ──────────────────────────────────────────────────────────────
# Part 2: The Self-Pruning Network
# ──────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    A feed-forward classifier for CIFAR-10 (32x32x3 = 3072-dim input)
    built entirely from PrunableLinear layers.

    Architecture:
        Flatten -> 3072 -> 1024 -> 512 -> 256 -> 10
    with BatchNorm and ReLU between hidden layers.
    """

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()

        # Prunable fully-connected layers
        self.fc1 = PrunableLinear(3072, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512,  256)
        self.fc4 = PrunableLinear(256,   10)

        # Batch normalisation for stable training
        self.bn1 = nn.BatchNorm1d(1024)
        self.bn2 = nn.BatchNorm1d(512)
        self.bn3 = nn.BatchNorm1d(256)

        # Dropout for additional regularisation
        self.dropout = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        x = self.fc4(x)                     # logits – no activation
        return x

    def prunable_layers(self):
        """Yield all PrunableLinear layers in the network."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module


# ──────────────────────────────────────────────────────────────
# Part 2 (cont.): Sparsity Regularisation Loss
# ──────────────────────────────────────────────────────────────

def compute_sparsity_loss(model: SelfPruningNet) -> torch.Tensor:
    """
    L1 penalty on all gate activations across every PrunableLinear layer.

    SparsityLoss = Σ_layers  Σ_ij  sigmoid(gate_scores_ij)

    Since sigmoid values are always positive, L1 = simple sum.
    """
    total = torch.tensor(0.0, device=DEVICE)
    for layer in model.prunable_layers():
        gates = torch.sigmoid(layer.gate_scores)   # keep in computation graph
        total = total + gates.sum()
    return total


def compute_total_loss(outputs: torch.Tensor,
                       targets: torch.Tensor,
                       model: SelfPruningNet,
                       lam: float) -> tuple:
    """
    Total Loss = CrossEntropyLoss + lambda * SparsityLoss

    Returns (total_loss, ce_loss_value, sparsity_loss_value) for logging.
    """
    ce_loss       = F.cross_entropy(outputs, targets)
    sparsity_loss = compute_sparsity_loss(model)
    total_loss    = ce_loss + lam * sparsity_loss
    return total_loss, ce_loss.item(), sparsity_loss.item()


# ──────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────

def get_dataloaders(batch_size: int = BATCH_SIZE):
    """Download CIFAR-10 and return train / test DataLoaders."""
    # Standard normalisation for CIFAR-10
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=transform_train)
    testset  = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=transform_test)

    train_loader = DataLoader(trainset, batch_size=batch_size,
                              shuffle=True,  num_workers=0, pin_memory=True)
    test_loader  = DataLoader(testset,  batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)
    return train_loader, test_loader


# ──────────────────────────────────────────────────────────────
# Part 3: Training Loop
# ──────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, lam, epoch):
    """Train for one epoch and return average losses."""
    model.train()
    running_total, running_ce, running_sp = 0.0, 0.0, 0.0
    n_batches = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        total_loss, ce_val, sp_val = compute_total_loss(outputs, labels, model, lam)
        total_loss.backward()
        optimizer.step()

        running_total += total_loss.item()
        running_ce    += ce_val
        running_sp    += sp_val
        n_batches     += 1

    avg_total = running_total / n_batches
    avg_ce    = running_ce    / n_batches
    avg_sp    = running_sp    / n_batches
    return avg_total, avg_ce, avg_sp


@torch.no_grad()
def evaluate(model, loader):
    """Evaluate model accuracy on the given data loader."""
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)
        total   += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return 100.0 * correct / total


def compute_sparsity_stats(model):
    """
    Compute the overall sparsity level of the network.

    Sparsity = percentage of gate values < PRUNE_THRESHOLD.
    """
    all_gates = []
    for layer in model.prunable_layers():
        all_gates.append(layer.get_gate_values().cpu().flatten())
    all_gates = torch.cat(all_gates)
    total_gates = all_gates.numel()
    pruned_gates = (all_gates < PRUNE_THRESHOLD).sum().item()
    sparsity_pct = 100.0 * pruned_gates / total_gates
    return sparsity_pct, all_gates.numpy()


def train_model(lam: float, num_epochs: int = NUM_EPOCHS):
    """
    Full training pipeline for a given λ value.

    Returns:
        model        - the trained SelfPruningNet
        test_acc     - final test accuracy (%)
        sparsity_pct - final sparsity level (%)
        gate_values  - numpy array of all final gate values
        history      - dict with per-epoch training metrics
    """
    print(f"\n{'='*60}")
    print(f"  Training with lambda = {lam}")
    print(f"{'='*60}")
    sys.stdout.flush()

    model     = SelfPruningNet().to(DEVICE)

    # Separate param groups: higher LR for gate_scores to accelerate pruning
    gate_params  = []
    other_params = []
    for name, param in model.named_parameters():
        if 'gate_scores' in name:
            gate_params.append(param)
        else:
            other_params.append(param)

    optimizer = optim.Adam([
        {'params': other_params, 'lr': LEARNING_RATE},
        {'params': gate_params,  'lr': GATE_LR},
    ], weight_decay=0)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    history = {"epoch": [], "total_loss": [], "ce_loss": [], "sp_loss": [],
               "train_acc": [], "test_acc": [], "sparsity": []}

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        avg_total, avg_ce, avg_sp = train_one_epoch(model, train_loader,
                                                     optimizer, lam, epoch)
        scheduler.step()

        train_acc = evaluate(model, train_loader)
        test_acc  = evaluate(model, test_loader)
        sparsity_pct, _ = compute_sparsity_stats(model)

        elapsed = time.time() - t0
        print(f"  Epoch {epoch:>2}/{num_epochs} | "
              f"Loss {avg_total:.4f} (CE {avg_ce:.4f} + lam*Sp {lam*avg_sp:.4f}) | "
              f"Train {train_acc:.1f}% | Test {test_acc:.1f}% | "
              f"Sparsity {sparsity_pct:.1f}% | {elapsed:.1f}s")
        sys.stdout.flush()

        history["epoch"].append(epoch)
        history["total_loss"].append(avg_total)
        history["ce_loss"].append(avg_ce)
        history["sp_loss"].append(avg_sp)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        history["sparsity"].append(sparsity_pct)

    # Final evaluation
    final_test_acc = evaluate(model, test_loader)
    final_sparsity, gate_values = compute_sparsity_stats(model)
    print(f"\n  [OK] Final Test Accuracy : {final_test_acc:.2f}%")
    print(f"  [OK] Final Sparsity      : {final_sparsity:.2f}%")
    print(f"  [OK] Total parameters    : {sum(p.numel() for p in model.parameters()):,}")
    print(f"  [OK] Total gate params   : {gate_values.size:,}")

    return model, final_test_acc, final_sparsity, gate_values, history


# ──────────────────────────────────────────────────────────────
# Visualisation Helpers
# ──────────────────────────────────────────────────────────────

def plot_gate_distribution(gate_values: np.ndarray, lam: float, filename: str):
    """
    Histogram of final gate values.  A successful model will show a large
    spike near 0 (pruned weights) and a cluster of values near 1 (kept weights).
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(gate_values, bins=100, color="#4C72B0", edgecolor="white",
            alpha=0.85, log=True)
    ax.set_xlabel("Gate Value (sigmoid of gate_score)", fontsize=12)
    ax.set_ylabel("Count (log scale)", fontsize=12)
    ax.set_title(f"Distribution of Gate Values -- lambda = {lam}", fontsize=14)
    ax.axvline(x=PRUNE_THRESHOLD, color="red", linestyle="--", linewidth=1.5,
               label=f"Prune threshold = {PRUNE_THRESHOLD}")
    ax.legend(fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    plt.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved gate distribution plot: {filename}")


def plot_training_curves(all_histories: dict, filename: str):
    """
    Side-by-side plots of test accuracy and sparsity across epochs
    for all λ values.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- Accuracy ---
    ax = axes[0]
    for lam, hist in all_histories.items():
        ax.plot(hist["epoch"], hist["test_acc"], label=f"lam={lam}", linewidth=2)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Test Accuracy Over Training", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Sparsity ---
    ax = axes[1]
    for lam, hist in all_histories.items():
        ax.plot(hist["epoch"], hist["sparsity"], label=f"lam={lam}", linewidth=2)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Sparsity Level (%)", fontsize=12)
    ax.set_title("Sparsity Over Training", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Loss ---
    ax = axes[2]
    for lam, hist in all_histories.items():
        ax.plot(hist["epoch"], hist["total_loss"], label=f"lam={lam}", linewidth=2)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Total Loss", fontsize=12)
    ax.set_title("Total Loss Over Training", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved training curves: {filename}")


def plot_sparsity_accuracy_tradeoff(results: list, filename: str):
    """Bar chart showing sparsity vs accuracy for each λ."""
    lambdas    = [r["lambda"] for r in results]
    accuracies = [r["test_accuracy"] for r in results]
    sparsities = [r["sparsity"] for r in results]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    x = np.arange(len(lambdas))
    width = 0.35

    bars1 = ax1.bar(x - width/2, accuracies, width, label="Test Accuracy (%)",
                    color="#4C72B0", alpha=0.85)
    ax1.set_ylabel("Test Accuracy (%)", fontsize=12, color="#4C72B0")
    ax1.tick_params(axis="y", labelcolor="#4C72B0")

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, sparsities, width, label="Sparsity (%)",
                    color="#DD8452", alpha=0.85)
    ax2.set_ylabel("Sparsity Level (%)", fontsize=12, color="#DD8452")
    ax2.tick_params(axis="y", labelcolor="#DD8452")

    ax1.set_xlabel("Lambda", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(l) for l in lambdas])
    ax1.set_title("Sparsity vs. Accuracy Trade-off", fontsize=14)

    # Annotate bars
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color="#4C72B0")
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color="#DD8452")

    fig.legend(loc="upper center", ncol=2, fontsize=11,
               bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved trade-off chart: {filename}")


def plot_per_layer_sparsity(model, lam, filename):
    """Horizontal bar chart showing sparsity per PrunableLinear layer."""
    layer_names, sparsities, total_params = [], [], []
    for name, module in model.named_modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gate_values().cpu().flatten().numpy()
            sp = 100.0 * (gates < PRUNE_THRESHOLD).sum() / gates.size
            layer_names.append(name)
            sparsities.append(sp)
            total_params.append(gates.size)

    fig, ax = plt.subplots(figsize=(9, 4))
    y_pos = np.arange(len(layer_names))
    colors = plt.cm.RdYlGn_r(np.array(sparsities) / 100.0)
    bars = ax.barh(y_pos, sparsities, color=colors, edgecolor="white", height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{n}  ({p:,} params)" for n, p in
                        zip(layer_names, total_params)], fontsize=10)
    ax.set_xlabel("Sparsity (%)", fontsize=12)
    ax.set_title(f"Per-Layer Sparsity -- lambda = {lam}", fontsize=13)
    ax.set_xlim(0, 105)
    for bar, sp in zip(bars, sparsities):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f"{sp:.1f}%", va="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved per-layer sparsity: {filename}")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Epochs: {NUM_EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LEARNING_RATE}")
    print(f"Lambdas to test: {LAMBDAS}")
    print(f"Prune threshold: {PRUNE_THRESHOLD}\n")

    # Create output directory for plots
    os.makedirs("results", exist_ok=True)

    # Load data once (shared across all runs)
    train_loader, test_loader = get_dataloaders()

    # Storage for comparison
    all_results   = []
    all_histories = {}
    best_model    = None
    best_accuracy = 0.0
    best_lambda   = None
    best_gates    = None

    for lam in LAMBDAS:
        model, test_acc, sparsity, gate_vals, history = train_model(lam)

        result = {
            "lambda":        lam,
            "test_accuracy": round(test_acc, 2),
            "sparsity":      round(sparsity, 2),
        }
        all_results.append(result)
        all_histories[lam] = history

        # Save gate distribution for this λ
        plot_gate_distribution(gate_vals, lam,
                               f"results/gate_distribution_lambda_{lam}.png")
        # Save per-layer sparsity
        plot_per_layer_sparsity(model, lam,
                                f"results/per_layer_sparsity_lambda_{lam}.png")

        # Track best model (highest accuracy among those with meaningful sparsity)
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            best_model    = model
            best_lambda   = lam
            best_gates    = gate_vals

    # ── Summary ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Lambda':<12} {'Test Accuracy':<18} {'Sparsity (%)':<15}")
    print(f"  {'------':<12} {'-------------':<18} {'------------':<15}")
    for r in all_results:
        print(f"  {r['lambda']:<12} {r['test_accuracy']:<18} {r['sparsity']:<15}")

    # Save aggregate plots
    plot_training_curves(all_histories, "results/training_curves.png")
    plot_sparsity_accuracy_tradeoff(all_results, "results/sparsity_accuracy_tradeoff.png")

    # Best model gate distribution (highlighted)
    plot_gate_distribution(best_gates, best_lambda,
                           "results/best_model_gate_distribution.png")

    # Save results JSON for the report
    with open("results/results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n  * Best model: lambda={best_lambda}  |  "
          f"Accuracy={best_accuracy:.2f}%  |  All plots saved in ./results/")
    print("  Done!")
