"""
train.py — main training entry point.

Usage:
    python train.py --mode dense          # Part 2: train without pruning
    python train.py --mode prune          # Part 3: train with saliency pruning
    python train.py --mode prune --criterion magnitude   # baseline magnitude pruning
    python train.py --mode pareto         # Part 4: sweep sparsity levels

All results are saved to plots/ and results/.
"""
from __future__ import annotations
import argparse
import json
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from engine.tensor import Tensor
from engine.loss import softmax_cross_entropy
from nn.mlp import MLP
from optim.adam import Adam
from data.dataset import DataLoader
from prune.masking import initialize_masks, apply_masks, achieved_sparsity
from prune.pruning import SaliencyPruner, MagnitudePruner

SEED = 42
np.random.seed(SEED)

os.makedirs("plots", exist_ok=True)
os.makedirs("results", exist_ok=True)


# ------------------------------------------------------------------ #
# Data loading
# ------------------------------------------------------------------ #

def get_data(n_train=10000, n_test=2000):
    """Try sklearn fetch, fall back to local CSV."""
    try:
        from data.dataset import load_fashion_mnist
        print("Loading Fashion-MNIST via sklearn (dataset fetch only)...")
        return load_fashion_mnist(n_train=n_train, n_test=n_test, seed=SEED)
    except Exception as e:
        print(f"sklearn fetch failed ({e}), trying local CSV...")
        from data.dataset import load_fashion_mnist_csv
        return load_fashion_mnist_csv("fmnist_small.csv", seed=SEED)


# ------------------------------------------------------------------ #
# Accuracy helper
# ------------------------------------------------------------------ #

def accuracy(model: MLP, X: np.ndarray, y: np.ndarray, batch_size: int = 256) -> float:
    correct = 0
    n = len(X)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = Tensor(X[start:end])
        logits = model(xb)
        preds = logits.data.argmax(axis=1)
        correct += (preds == y[start:end]).sum()
    return correct / n


# ------------------------------------------------------------------ #
# Part 2 — Dense training
# ------------------------------------------------------------------ #

def train_dense(
    layer_sizes=(784, 128, 64, 10),
    epochs=30,
    lr=1e-3,
    batch_size=64,
    verbose=True,
):
    X_train, y_train, X_test, y_test = get_data()
    model = MLP(list(layer_sizes))
    optimizer = Adam(model.parameters(), lr=lr)
    loader = DataLoader(X_train, y_train, batch_size=batch_size, seed=SEED)

    train_losses, train_accs, test_accs = [], [], []

    print(f"\n{'='*60}")
    print("PART 2 — Dense Training on Fashion-MNIST")
    print(f"Architecture: {layer_sizes}, Optimizer: Adam, LR: {lr}")
    print(f"{'='*60}")

    for epoch in range(epochs):
        epoch_losses = []
        for Xb, yb in loader:
            model.zero_grad()
            xb_t = Tensor(Xb)
            logits = model(xb_t)
            loss = softmax_cross_entropy(logits, yb)
            loss.backward()
        
            optimizer.step()
        
            epoch_losses.append(float(loss.data))

        avg_loss = np.mean(epoch_losses)
        tr_acc = accuracy(model, X_train, y_train)
        te_acc = accuracy(model, X_test, y_test)
        train_losses.append(avg_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)

        if verbose:
            print(f"Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.4f} | "
                  f"Train: {tr_acc:.3f} | Test: {te_acc:.3f}")

    # Save learning curve plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, label="Train Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Training Loss")
    ax1.legend()
    ax2.plot(train_accs, label="Train Acc")
    ax2.plot(test_accs, label="Test Acc")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curve"); ax2.legend()
    plt.tight_layout()
    plt.savefig("plots/dense_training_curve.png", dpi=120)
    plt.close()
    print(f"\nFinal test accuracy: {test_accs[-1]:.4f}")
    print("Plot saved: plots/dense_training_curve.png")
    return model, test_accs[-1]


# ------------------------------------------------------------------ #
# Part 3 — Self-pruning training
# ------------------------------------------------------------------ #

def train_with_pruning(
    layer_sizes=(784, 128, 64, 10),
    epochs=40,
    lr=1e-3,
    batch_size=64,
    target_sparsity=0.90,
    criterion="saliency",
    allow_regrowth=False,
    verbose=True,
    seed=SEED,
):
    np.random.seed(seed)
    X_train, y_train, X_test, y_test = get_data()
    model = MLP(list(layer_sizes))
    optimizer = Adam(model.parameters(), lr=lr)
    loader = DataLoader(X_train, y_train, batch_size=batch_size, seed=seed)

    # Initialize masks (all True = all alive)
    initialize_masks(model)

    # Estimate total steps
    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch
    start_step = steps_per_epoch * 2    # let the network warm up for 2 epochs
    end_step = int(total_steps * 0.75)  # reach target sparsity at 75% of training

    if criterion == "saliency":
        pruner = SaliencyPruner(
            model,
            target_sparsity=target_sparsity,
            start_step=start_step,
            end_step=end_step,
            prune_freq=max(1, steps_per_epoch // 2),
            ema_decay=0.9,
            allow_regrowth=allow_regrowth,
        )
    else:  # magnitude baseline
        pruner = MagnitudePruner(
            model,
            target_sparsity=target_sparsity,
            start_step=start_step,
            end_step=end_step,
            prune_freq=max(1, steps_per_epoch // 2),
        )

    if verbose:
        print(f"\n{'='*60}")
        print(f"PART 3 — {criterion.capitalize()} Pruning | Target: {target_sparsity:.0%}")
        print(f"Architecture: {layer_sizes}, LR: {lr}, Epochs: {epochs}")
        print(f"{'='*60}")

    train_losses, test_accs, sparsities = [], [], []
    global_step = 0

    for epoch in range(epochs):
        epoch_losses = []
        for Xb, yb in loader:
            model.zero_grad()
            xb_t = Tensor(Xb)
            logits = model(xb_t)
            loss = softmax_cross_entropy(logits, yb)
            loss.backward()

            # Update saliency BEFORE zero_grad (we need the gradients)
            pruner.update_saliency()

            optimizer.step()
            apply_masks(model)  # ensure pruned weights stay exactly zero

            # Maybe prune after optimizer step
            pruner.maybe_prune(global_step)

            epoch_losses.append(float(loss.data))
            global_step += 1

        avg_loss = np.mean(epoch_losses)
        te_acc = accuracy(model, X_test, y_test)
        sp = achieved_sparsity(model)
        train_losses.append(avg_loss)
        test_accs.append(te_acc)
        sparsities.append(sp)

        if verbose:
            print(f"Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.4f} | "
                  f"Test: {te_acc:.3f} | Sparsity: {sp:.2%}")

    final_acc = accuracy(model, X_test, y_test)
    final_sparsity = achieved_sparsity(model)
    if verbose:
        print(f"\nFinal test accuracy: {final_acc:.4f} | Final sparsity: {final_sparsity:.2%}")

    return model, final_acc, final_sparsity, test_accs, sparsities


# ------------------------------------------------------------------ #
# Part 4 — Pareto sweep
# ------------------------------------------------------------------ #

def run_pareto_sweep(
    sparsity_levels=(0.0, 0.5, 0.75, 0.90, 0.95),
    n_seeds=3,
    epochs=40,
):
    print(f"\n{'='*60}")
    print("PART 4 — Pareto Sweep: Sparsity vs Accuracy")
    print(f"Sparsity levels: {sparsity_levels}")
    print(f"Seeds per level: {n_seeds}, Epochs: {epochs}")
    print(f"{'='*60}")

    results = {
        "saliency": {},
        "magnitude": {},
    }

    for sparsity in sparsity_levels:
        for crit in ["saliency", "magnitude"]:
            accs = []
            achieved = []
            for seed in range(n_seeds):
                print(f"\n  {crit} | target={sparsity:.0%} | seed={seed}")
                _, acc, sp, _, _ = train_with_pruning(
                    target_sparsity=sparsity,
                    criterion=crit,
                    epochs=epochs,
                    verbose=False,
                    seed=seed,
                )
                accs.append(acc)
                achieved.append(sp)
                print(f"    → acc={acc:.4f}, sparsity={sp:.2%}")

            results[crit][sparsity] = {
                "accs": accs,
                "achieved": achieved,
                "mean_acc": float(np.mean(accs)),
                "std_acc": float(np.std(accs)),
                "mean_sparsity": float(np.mean(achieved)),
            }

    # Save raw numbers
    with open("results/pareto_results.json", "w") as f:
        # Convert float keys to strings for JSON
        serializable = {
            crit: {str(k): v for k, v in vals.items()}
            for crit, vals in results.items()
        }
        json.dump(serializable, f, indent=2)

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {"saliency": "#2563EB", "magnitude": "#DC2626"}
    markers = {"saliency": "o", "magnitude": "s"}

    for crit in ["saliency", "magnitude"]:
        xs, ys, yerr = [], [], []
        for sp in sparsity_levels:
            r = results[crit][sp]
            xs.append(r["mean_sparsity"] * 100)
            ys.append(r["mean_acc"] * 100)
            yerr.append(r["std_acc"] * 100)
        ax.errorbar(
            xs, ys, yerr=yerr,
            label=f"{crit.capitalize()} pruning",
            color=colors[crit],
            marker=markers[crit],
            linewidth=2,
            markersize=8,
            capsize=4,
        )

    ax.set_xlabel("Achieved Sparsity (%)", fontsize=13)
    ax.set_ylabel("Test Accuracy (%)", fontsize=13)
    ax.set_title("Sparsity–Accuracy Pareto Curve\nFashion-MNIST (mean ± std over seeds)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/pareto_curve.png", dpi=150)
    plt.close()
    print("\nPareto curve saved: plots/pareto_curve.png")
    print("Raw results saved: results/pareto_results.json")

    # Print falsifiable claim
    if 0.90 in sparsity_levels:
        s_acc = results["saliency"][0.90]["mean_acc"] * 100
        s_std = results["saliency"][0.90]["std_acc"] * 100
        m_acc = results["magnitude"][0.90]["mean_acc"] * 100
        m_std = results["magnitude"][0.90]["std_acc"] * 100
        print(f"\n{'='*60}")
        print("FALSIFIABLE CLAIM:")
        print(f"  At ~90% sparsity, saliency pruning retains {s_acc:.1f}% ± {s_std:.1f}% accuracy")
        print(f"  vs. magnitude pruning at {m_acc:.1f}% ± {m_std:.1f}%,")
        print(f"  averaged over {n_seeds} random seeds (seeds 0–{n_seeds-1}).")
        print(f"  Raw numbers committed to results/pareto_results.json.")
        print(f"{'='*60}")

    return results


# ------------------------------------------------------------------ #
# FLOPs / inference cost measurement (Part 4)
# ------------------------------------------------------------------ #

def measure_inference_cost(model: MLP, X: np.ndarray, n_reps: int = 50):
    """
    Measure actual inference wall-clock time and compute theoretical FLOPs.

    We implement a sparse-aware forward pass that counts only multiplications
    involving alive (non-zero) weights, giving an honest FLOP count.
    For timing, we use the standard (dense) forward pass and note explicitly
    that this does NOT reflect the speedup achievable with sparse kernels.
    """
    # Theoretical FLOPs (sparse-aware: count only active weights)
    flops = 0
    for layer in model.layers:
        mask = layer.W._mask
        if mask is None:
            alive = layer.W.data.size
        else:
            alive = int(mask.sum())
        # Each active weight contributes one multiply-add per sample in a batch
        flops += alive * 2  # 2 FLOPs per MAC (multiply + accumulate)

    # Wall-clock timing (dense forward — honest caveat printed below)
    xb = Tensor(X[:256])
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        _ = model(xb)
        times.append(time.perf_counter() - t0)

    mean_ms = np.mean(times) * 1000
    return {
        "theoretical_flops_per_sample": flops,
        "active_weights": model.active_weights(),
        "total_weights": model.total_weights(),
        "sparsity": model.overall_sparsity(),
        "dense_inference_ms_per_256": mean_ms,
        "note": (
            "Wall-clock time uses a dense NumPy forward pass (multiplies by zero). "
            "True speedup requires sparse BLAS/CSR kernels not implemented here. "
            "Theoretical FLOPs count only active (non-masked) multiply-accumulates."
        ),
    }


# ------------------------------------------------------------------ #
# CLI
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AQUA Self-Pruning Network")
    parser.add_argument("--mode", choices=["dense", "prune", "pareto"],
                        default="dense")
    parser.add_argument("--criterion", choices=["saliency", "magnitude"],
                        default="saliency")
    parser.add_argument("--sparsity", type=float, default=0.90)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--regrowth", action="store_true",
                        help="Enable weight regrowth (bonus feature)")
    args = parser.parse_args()

    if args.mode == "dense":
        train_dense(epochs=args.epochs)

    elif args.mode == "prune":
        model, acc, sp, test_accs, sparsities = train_with_pruning(
            target_sparsity=args.sparsity,
            criterion=args.criterion,
            epochs=args.epochs,
            allow_regrowth=args.regrowth,
        )
        cost = measure_inference_cost(model, np.random.rand(256, 784))
        print("\nInference cost report:")
        for k, v in cost.items():
            print(f"  {k}: {v}")

        # Save pruning dynamics plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(test_accs)
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Test Accuracy")
        ax1.set_title(f"Test Accuracy ({args.criterion} pruning)")
        ax2.plot([s * 100 for s in sparsities])
        ax2.axhline(args.sparsity * 100, ls="--", color="red", label="Target")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Sparsity (%)")
        ax2.set_title("Achieved Sparsity"); ax2.legend()
        plt.tight_layout()
        fname = f"plots/pruning_{args.criterion}_{int(args.sparsity*100)}pct.png"
        plt.savefig(fname, dpi=120)
        plt.close()
        print(f"Pruning dynamics plot saved: {fname}")

    elif args.mode == "pareto":
        run_pareto_sweep(epochs=args.epochs)