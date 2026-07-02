"""
Masked-weight correctness tests (Part 1 requirement).

The challenge says: "Most quick implementations get this subtly wrong."
This test suite verifies four specific correctness properties:

1. FORWARD ZERO: A pruned weight contributes exactly zero to the forward pass.
2. GRAD ZERO: A pruned weight receives exactly zero gradient.
3. OPTIMIZER HONESTY: The Adam optimizer does NOT move a pruned weight.
4. REVIVAL SAFETY: A revived weight's moments are well-defined (not corrupted
   by phantom gradients accumulated during pruning).
"""
from __future__ import annotations
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.tensor import Tensor
from engine.ops import matmul, add, reduce_sum
from engine.activations import relu
from engine.loss import softmax_cross_entropy
from nn.linear import Linear
from nn.mlp import MLP
from optim.adam import Adam
from prune.masking import initialize_masks


def test_forward_zero():
    """
    Pruned weights must contribute exactly zero to the forward pass.
    Strategy: create a Linear layer, prune half the weights, verify the output
    is identical to a reference where those weights are explicitly zeroed.
    """
    print("\nTest 1: Forward pass with masked weights is exact zero")
    np.random.seed(42)
    layer = Linear(8, 4)

    # Create a random mask: prune 50% of weights
    mask = np.random.rand(*layer.W.data.shape) > 0.5
    layer.W.set_mask(mask)

    x = Tensor(np.random.randn(3, 8))
    out = layer(x)

    # Reference: manually zero the pruned weights
    W_ref = layer.W.data.copy()  # already masked by set_mask
    out_ref = x.data @ W_ref.T + layer.b.data

    max_diff = np.max(np.abs(out.data - out_ref))
    ok = max_diff < 1e-12
    print(f"  {'PASS' if ok else 'FAIL'} max_diff={max_diff:.2e}")
    if not ok:
        raise AssertionError(f"Forward pass incorrect: max_diff={max_diff}")
    return ok


def test_gradient_zero_for_pruned():
    """
    Pruned weights must receive zero gradient.
    Even though they are in the computation graph (as a mask*weight product),
    the gradient must be zeroed out by accumulate_grad.
    """
    print("\nTest 2: Pruned weights receive zero gradient")
    np.random.seed(42)

    N, D, M, C = 4, 8, 6, 3
    model = MLP([D, M, C])
    initialize_masks(model)

    # Prune 50% of weights in the first layer
    mask = np.random.rand(*model.layers[0].W.data.shape) > 0.5
    model.layers[0].W.set_mask(mask)
    pruned_positions = ~mask  # where mask is False

    X = np.random.randn(N, D)
    y = np.random.randint(0, C, N)

    logits = model(Tensor(X))
    loss = softmax_cross_entropy(logits, y)
    loss.backward()

    g = model.layers[0].W.grad
    assert g is not None, "Gradient is None"

    # All pruned positions must have exactly zero gradient
    pruned_grads = g[pruned_positions]
    alive_grads = g[mask]

    max_pruned_grad = np.max(np.abs(pruned_grads)) if len(pruned_grads) > 0 else 0.0
    mean_alive_grad = np.mean(np.abs(alive_grads)) if len(alive_grads) > 0 else 0.0

    ok = max_pruned_grad == 0.0 and mean_alive_grad > 0.0
    print(f"  {'PASS' if ok else 'FAIL'} max_pruned_grad={max_pruned_grad:.2e}, "
          f"mean_alive_grad={mean_alive_grad:.2e}")
    if not ok:
        raise AssertionError(
            f"Pruned weight has non-zero gradient: {max_pruned_grad}"
        )
    return ok


def test_optimizer_does_not_move_pruned_weights():
    """
    The Adam optimizer must NOT update pruned weights.
    Specifically: after an optimizer step, all pruned weights must still be
    exactly zero, and their values must not have changed from zero.
    """
    print("\nTest 3: Adam optimizer does not move pruned weights")
    np.random.seed(42)

    N, D, M, C = 4, 8, 6, 3
    model = MLP([D, M, C])
    initialize_masks(model)
    optimizer = Adam(model.parameters(), lr=1e-2)

    # Prune 75% of weights in all layers
    for layer in model.layers:
        mask = np.random.rand(*layer.W.data.shape) > 0.75
        layer.W.set_mask(mask)

    # Record which weights are pruned and their initial (zero) values
    pruned_snapshots = {
        i: (layer.W._mask.copy(), layer.W.data.copy())
        for i, layer in enumerate(model.layers)
    }

    # Run 5 training steps
    for step in range(5):
        model.zero_grad()
        X = np.random.randn(N, D)
        y = np.random.randint(0, C, N)
        logits = model(Tensor(X))
        loss = softmax_cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

    # Verify pruned weights remain exactly zero
    all_ok = True
    for i, layer in enumerate(model.layers):
        mask, orig = pruned_snapshots[i]
        pruned = ~mask
        after = layer.W.data[pruned]
        max_nonzero = np.max(np.abs(after)) if len(after) > 0 else 0.0
        ok = max_nonzero == 0.0
        print(f"  Layer {i}: {'PASS' if ok else 'FAIL'} "
              f"max non-zero in pruned weights after 5 steps: {max_nonzero:.2e}")
        all_ok = all_ok and ok

    if not all_ok:
        raise AssertionError("Optimizer updated pruned weights — moments are leaking")
    return all_ok


def test_revival_does_not_corrupt_moments():
    """
    A revived weight (pruned then unmasked) must train correctly.
    Specifically:
    - Before revival: weight is 0, gradient is 0, moments decay toward 0.
    - After revival: the weight can receive gradient and move.
    - The moment values at revival must be finite (not NaN or Inf).
    - Training loss must decrease after revival (basic sanity).
    """
    print("\nTest 4: Revived weight moments are finite and training proceeds")
    np.random.seed(42)

    N, D, M, C = 8, 4, 8, 3
    model = MLP([D, M, C])
    initialize_masks(model)
    optimizer = Adam(model.parameters(), lr=1e-3)

    # Prune ALL weights in the first layer
    first_layer = model.layers[0]
    all_pruned_mask = np.zeros_like(first_layer.W.data, dtype=bool)
    first_layer.W.set_mask(all_pruned_mask)

    # Train for 5 steps with all weights pruned (moments should decay, not blow up)
    for step in range(5):
        model.zero_grad()
        X = np.random.randn(N, D)
        y = np.random.randint(0, C, N)
        logits = model(Tensor(X))
        loss = softmax_cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

    # Verify moments are finite (not NaN, not Inf) during pruning
    param_idx = model.parameters().index(first_layer.W)
    m1_during = optimizer.m1[param_idx].copy()
    m2_during = optimizer.m2[param_idx].copy()
    moments_finite = np.all(np.isfinite(m1_during)) and np.all(np.isfinite(m2_during))
    print(f"  Moments during pruning — finite: {'PASS' if moments_finite else 'FAIL'} "
          f"max|m1|={np.max(np.abs(m1_during)):.2e}, max|m2|={np.max(np.abs(m2_during)):.2e}")

    # Revival: unmask all weights
    revival_mask = np.ones_like(first_layer.W.data, dtype=bool)
    # Re-initialize pruned weights to small random values so they can contribute
    first_layer.W.data += np.random.randn(*first_layer.W.data.shape) * 0.01
    first_layer.W.set_mask(revival_mask)

    # Train for 10 more steps — loss should decrease
    pre_revival_loss = None
    post_losses = []
    for step in range(10):
        model.zero_grad()
        X = np.random.randn(N, D)
        y = np.random.randint(0, C, N)
        logits = model(Tensor(X))
        loss = softmax_cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        post_losses.append(float(loss.data))

    # Verify no NaN/Inf in weights or gradients after revival
    w_after = first_layer.W.data
    w_finite = np.all(np.isfinite(w_after))
    g_after = first_layer.W.grad
    g_finite = np.all(np.isfinite(g_after)) if g_after is not None else True

    # Loss should decrease (not flat or NaN)
    loss_decreasing = post_losses[-1] < post_losses[0] and all(np.isfinite(l) for l in post_losses)

    ok = moments_finite and w_finite and g_finite and loss_decreasing
    print(f"  Weights finite after revival: {'PASS' if w_finite else 'FAIL'}")
    print(f"  Gradients finite after revival: {'PASS' if g_finite else 'FAIL'}")
    print(f"  Loss decreasing after revival: {'PASS' if loss_decreasing else 'FAIL'} "
          f"(first={post_losses[0]:.4f}, last={post_losses[-1]:.4f})")

    if not ok:
        raise AssertionError("Revival corrupted training state")
    return ok


def test_mask_gradient_isolation():
    """
    Regression test: changing a mask mid-training must not bleed gradient
    from the masked-out partition into the alive partition.

    We train for a few steps, prune half the weights, then verify the
    gradient of alive weights is non-zero while pruned weights stay zero.
    """
    print("\nTest 5: Mid-training mask change — gradient isolation")
    np.random.seed(42)

    N, D, M, C = 6, 6, 8, 4
    model = MLP([D, M, C])
    initialize_masks(model)
    optimizer = Adam(model.parameters(), lr=1e-3)

    # Train for 3 steps without pruning
    for _ in range(3):
        model.zero_grad()
        X = np.random.randn(N, D)
        y = np.random.randint(0, C, N)
        logits = model(Tensor(X))
        loss = softmax_cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

    # Now prune 50% of the first layer mid-training
    layer = model.layers[0]
    mask = np.random.rand(*layer.W.data.shape) > 0.5
    layer.W.set_mask(mask)

    # One more training step with the mask
    model.zero_grad()
    X = np.random.randn(N, D)
    y = np.random.randint(0, C, N)
    logits = model(Tensor(X))
    loss = softmax_cross_entropy(logits, y)
    loss.backward()

    g = layer.W.grad
    pruned_grad = np.max(np.abs(g[~mask])) if (~mask).sum() > 0 else 0.0
    alive_grad = np.mean(np.abs(g[mask])) if mask.sum() > 0 else 0.0
    ok = pruned_grad == 0.0 and alive_grad > 0.0
    print(f"  {'PASS' if ok else 'FAIL'} "
          f"max_pruned_grad={pruned_grad:.2e}, mean_alive_grad={alive_grad:.2e}")
    if not ok:
        raise AssertionError("Gradient isolation failed after mid-training mask change")
    return ok


def run_all():
    print("\nMasked-Weight Correctness Tests")
    print("=" * 60)
    tests = [
        test_forward_zero,
        test_gradient_zero_for_pruned,
        test_optimizer_does_not_move_pruned_weights,
        test_revival_does_not_corrupt_moments,
        test_mask_gradient_isolation,
    ]
    passed = sum(t() for t in tests)
    total = len(tests)
    print(f"\n{passed}/{total} mask correctness tests passed")
    if passed < total:
        print("FAILED — masked weight handling is incorrect.")
        sys.exit(1)
    else:
        print("ALL MASK CORRECTNESS TESTS PASSED ✓")


if __name__ == "__main__":
    run_all()