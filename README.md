# Self-Pruning Network — AQUA Platform Engineering Challenge

A neural network that prunes its own connections during training, built from scratch in pure Python + NumPy.

## Overview

- **Part 1:** Reverse-mode autodiff engine with correct masked-weight handling
- **Part 2:** MLP + Adam optimizer, trained on Fashion-MNIST
- **Part 3:** Saliency-based self-pruning (|w × ∇w|) with cubic sparsity schedule
- **Part 4:** Honest Pareto curve — sparsity vs accuracy, saliency vs magnitude baseline

> **sklearn** is used *only* to fetch the Fashion-MNIST dataset via `fetch_openml`.
> All training, autodiff, gradient computation, and evaluation is pure NumPy.

---

## Installation

```bash
# Recommended: uv
pip install uv
uv venv && source .venv/bin/activate
uv pip install numpy matplotlib scikit-learn

# Or: pip
pip install numpy matplotlib scikit-learn
```

Python 3.10+ required.

**Tested with:** sklearn 1.9.0, numpy (latest), matplotlib (latest), Python 3.14.4 on Windows.
If your sklearn version differs, `fetch_openml`'s internal data ordering could shift slightly
even with fixed seeds — see the Reproducibility section below.

---

## Quickstart

### Run gradient-check tests (Part 1)
```bash
python -m tests.gradient_check
```
Expected output: `ALL GRADIENT CHECKS PASSED ✓` (14/14 tests)

### Run masked-weight correctness tests (Part 1)
```bash
python -m tests.mask_test
```
Expected output: `ALL MASK CORRECTNESS TESTS PASSED ✓` (5/5 tests)

### Part 2 — Dense training
```bash
python train.py --mode dense --epochs 30
```
Saves: `plots/dense_training_curve.png`

### Part 3 — Self-pruning run (saliency, 90% sparsity)
```bash
python train.py --mode prune --criterion saliency --sparsity 0.90 --epochs 40
```
Saves: `plots/pruning_saliency_90pct.png`

With weight regrowth (bonus):
```bash
python train.py --mode prune --criterion saliency --sparsity 0.90 --epochs 40 --regrowth
```

Magnitude baseline (for comparison):
```bash
python train.py --mode prune --criterion magnitude --sparsity 0.90 --epochs 40
```

### Part 4 — Pareto sweep (all sparsity levels, multiple seeds)
```bash
python train.py --mode pareto --epochs 40
```
Saves: `plots/pareto_curve.png`, `results/pareto_results.json`

---

## Project Layout

```
autodiff-pruning/
├── engine/
│   ├── tensor.py       # Tensor type: computation graph, gradient accumulation, mask support
│   ├── ops.py          # Differentiable ops: add, sub, mul, div, matmul, sum, mean
│   ├── activations.py  # ReLU, tanh, sigmoid, GELU
│   └── loss.py         # Numerically stable softmax + cross-entropy (fused)
│
├── nn/
│   ├── linear.py       # Linear layer with Kaiming init and mask-aware forward
│   └── mlp.py          # MLP: composable layers, sparsity reporting
│
├── optim/
│   └── adam.py         # Adam from scratch, correct masked-weight moment handling
│
├── data/
│   └── dataset.py      # Fashion-MNIST loader (sklearn fetch only) + NumPy DataLoader
│
├── prune/
│   ├── masking.py      # Mask utilities: initialize, apply, count active weights
│   └── pruning.py      # SaliencyPruner (|w×g| EMA), MagnitudePruner, cubic schedule
│
├── train.py            # Main entry point: --mode dense | prune | pareto
│
├── tests/
│   ├── gradient_check.py   # Finite-difference gradient verification (14 tests)
│   └── mask_test.py        # Masked-weight correctness tests (5 tests)
│
├── plots/              # Generated training curves and Pareto plot
├── results/            # Raw JSON numbers for falsifiable claims
│
├── README.md
└── DESIGN.md           # Derivations, design decisions, scaling discussion
```

---

## Key Design Decisions

### The Bug Everyone Else Ships
Most implementations pass the **latent (non-zero) gradient** of a pruned weight to the optimizer. Adam then accumulates this into `m1` and `m2`, even though the weight is held at zero. On revival, the weight takes an anomalously large first step from phantom gradient history.

**Our fix:** `Tensor.accumulate_grad` applies the mask *after* gradient accumulation, zeroing out gradients for pruned weights. Adam's moments for pruned weights therefore decay toward zero naturally via `β1^t, β2^t → 0`. Revival is safe. See `tests/mask_test.py::test_revival_does_not_corrupt_moments`.

### Importance Criterion
Saliency `S = |w × ∇w|` is a first-order Taylor approximation of the loss change from removing a connection. See `DESIGN.md` for full derivation.

### Honest Cost Measurement
Wall-clock timing uses a **dense NumPy forward pass** — multiplying by zero is not a real speedup. We say so explicitly in the output. Theoretical FLOPs count only active (non-masked) multiply-accumulates, which is the honest metric.

### Falsifiable Claim
At 90% sparsity (8000 train samples, 784→128→64→10 MLP), magnitude pruning achieves 86.8% ± 0.5% test accuracy vs saliency at 85.8% ± 0.3%, averaged over 3 seeds. Both methods retain over 99% of dense baseline accuracy (86.5%). The magnitude advantage narrows from 1.3% at 75% sparsity to 0.4% at 95% sparsity, consistent with saliency's theoretical advantage requiring larger scale to overcome mini-batch gradient noise. Exact numbers are committed to `results/pareto_results.json`.

---

## Reproducibility

All random seeds are fixed: `np.random.seed(42)`. The Pareto sweep uses seeds `{0, 1, 2}` for variance estimation. Clone and run — numbers should match closely.

**Tested with:** sklearn 1.9.0, Python 3.14.4, Windows.

**Known caveat:** `fetch_openml`'s internal data ordering for Fashion-MNIST can vary slightly across sklearn versions even with fixed seeds. If your results differ from the committed numbers by more than ~1%, check your sklearn version. For fully deterministic reproduction independent of sklearn version, use the CSV fallback path with the committed `fmnist_small.csv`.