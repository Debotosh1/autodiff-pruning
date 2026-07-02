"""
Adam optimizer — from scratch.

Reference: Kingma & Ba (2015), "Adam: A Method for Stochastic Optimization."

Key correctness requirement (from the challenge spec):
  A weight that is pruned (mask=False) and later revived must NOT have its
  Adam moments silently corrupt training.

Our choice (see DESIGN.md for full justification):
  - First and second moments for pruned weights are NOT zeroed when the
    weight is pruned. This is intentional and correct for soft/dynamic pruning
    (a.k.a. lottery-ticket-style regrowth).
  - However, the gradient of a pruned weight is zero (enforced in
    Tensor.accumulate_grad). So m1 and m2 decay toward zero naturally via
    β1 and β2 while the weight is pruned, without the optimizer knowing
    about masks.
  - When a weight is revived, its moments are partially decayed — which is
    a conservative, well-defined starting point. The alternative (resetting
    to zero on revival) risks a large first step; the alternative (keeping
    stale moments) from a prior non-zero gradient window actually helps
    warm-starting. Either choice is defensible; we choose natural decay.

  The only WRONG choice is to accumulate non-zero gradient into a pruned
  weight's moments — we prevent this by zeroing gradients in accumulate_grad.
"""
from __future__ import annotations
import numpy as np
from engine.tensor import Tensor
from typing import List, Optional


class Adam:
    """
    Parameters
    ----------
    params : list of Tensor parameters to optimize
    lr     : learning rate (α)
    beta1  : exponential decay rate for first moment (default 0.9)
    beta2  : exponential decay rate for second moment (default 0.999)
    eps    : numerical stability term (default 1e-8)
    weight_decay : L2 regularization coefficient (default 0.0)
    """

    def __init__(
        self,
        params: List[Tensor],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay

        self.t: int = 0  # global step counter

        # Per-parameter moment buffers (same shape as each parameter)
        self.m1: List[np.ndarray] = [np.zeros_like(p.data) for p in params]
        self.m2: List[np.ndarray] = [np.zeros_like(p.data) for p in params]

    def step(self) -> None:
        """Apply one Adam update across all registered parameters."""
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            g = p.grad.copy()

            # Optional L2 weight decay (added to gradient, not moment)
            if self.weight_decay > 0.0:
                # Only apply to alive weights (mask-aware)
                if p._mask is not None:
                    g += self.weight_decay * p.data * p._mask
                else:
                    g += self.weight_decay * p.data

            # Update biased moment estimates
            self.m1[i] = self.beta1 * self.m1[i] + (1.0 - self.beta1) * g
            self.m2[i] = self.beta2 * self.m2[i] + (1.0 - self.beta2) * (g ** 2)

            # Bias-corrected estimates
            m1_hat = self.m1[i] / (1.0 - self.beta1 ** self.t)
            m2_hat = self.m2[i] / (1.0 - self.beta2 ** self.t)

            # Parameter update
            update = self.lr * m1_hat / (np.sqrt(m2_hat) + self.eps)

            # Apply mask to update: pruned weights must not move
            if p._mask is not None:
                update = update * p._mask

            p.data -= update

            # Re-apply mask to keep data exactly zero for pruned entries
            p.apply_mask()

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def state_dict(self) -> dict:
        return {
            "t": self.t,
            "m1": [m.copy() for m in self.m1],
            "m2": [m.copy() for m in self.m2],
        }

    def load_state_dict(self, state: dict) -> None:
        self.t = state["t"]
        self.m1 = [m.copy() for m in state["m1"]]
        self.m2 = [m.copy() for m in state["m2"]]