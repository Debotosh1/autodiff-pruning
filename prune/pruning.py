"""
Importance-based pruning (Part 3).

IMPORTANCE CRITERION — Saliency (|w × ∇w|)
============================================

We want to approximate the loss increase from removing connection w_ij:
  ΔL ≈ L(w with w_ij=0) - L(w)

By a first-order Taylor expansion around the current weights:
  ΔL ≈ -w_ij * (∂L/∂w_ij)

(The sign: removing w_ij means setting it to zero, i.e. a perturbation of -w_ij.)

The saliency score is |w_ij * ∂L/∂w_ij| — the magnitude of this first-order
approximation. Connections with small saliency can be removed with small
expected loss increase.

Why better than magnitude only?
- Magnitude pruning assumes large weights are important. But a large weight
  with a near-zero gradient contributes little to the loss and can be safely
  removed.
- Saliency captures both: a weight is important only if it is large AND
  sits on a high-gradient path.
- This is equivalent to the Taylor-expansion criterion used in
  Molchanov et al. (2017) "Pruning Convolutional Neural Networks for
  Resource Efficient Inference."

We use an Exponential Moving Average (EMA) of the saliency over recent
batches to reduce variance from mini-batch gradient noise:
  S_t = α * S_{t-1} + (1-α) * |w * grad|
This is more stable than a single-batch estimate.

PRUNING SCHEDULE — Cubic ramp
==============================
We ramp sparsity gradually from 0 to target_sparsity using a cubic schedule:
  s(t) = target * (1 - (1 - t/T)^3)
where t is the current pruning step and T is the total number of pruning steps.

Why cubic instead of linear?
- Cubic is slower at the start (when the network is still learning) and
  faster in the middle, matching the learning dynamics.
- Abrupt early pruning hurts accuracy irreversibly.
- This schedule is standard in SparseGPT, GMP (Zhu & Gupta 2018), etc.

REGROWTH (bonus)
================
We optionally allow reviving pruned connections if their saliency is high:
a pruned connection can return if its |w * grad| (or gradient magnitude,
since w=0) exceeds the revival threshold. We use |grad| for pruned weights
(since w=0, the product is always 0 — we fall back to |grad| for revival).
"""
from __future__ import annotations
import numpy as np
from nn.mlp import MLP
from prune.masking import count_active, count_total
from typing import Optional


class SaliencyPruner:
    """
    Gradual saliency-based pruner with an optional cubic schedule.

    Parameters
    ----------
    model           : MLP to prune
    target_sparsity : fraction of weights to remove by end of training
    start_step      : training step at which pruning begins
    end_step        : training step at which target sparsity is reached
    prune_freq      : how many steps between pruning updates
    ema_decay       : decay coefficient for saliency EMA
    allow_regrowth  : whether pruned connections can be revived
    regrowth_factor : fraction of currently pruned weights to consider for regrowth
    """

    def __init__(
        self,
        model: MLP,
        target_sparsity: float = 0.90,
        start_step: int = 100,
        end_step: int = 2000,
        prune_freq: int = 50,
        ema_decay: float = 0.9,
        allow_regrowth: bool = False,
        regrowth_factor: float = 0.1,
    ):
        self.model = model
        self.target_sparsity = target_sparsity
        self.start_step = start_step
        self.end_step = end_step
        self.prune_freq = prune_freq
        self.ema_decay = ema_decay
        self.allow_regrowth = allow_regrowth
        self.regrowth_factor = regrowth_factor

        # Initialize saliency EMA buffers
        self._saliency: list[np.ndarray] = [
            np.zeros_like(layer.W.data) for layer in model.layers
        ]

    # ------------------------------------------------------------------
    # Schedule
    # ------------------------------------------------------------------

    def _target_sparsity_at(self, step: int) -> float:
        """Cubic ramp: 0 → target_sparsity over [start_step, end_step]."""
        if step <= self.start_step:
            return 0.0
        if step >= self.end_step:
            return self.target_sparsity
        progress = (step - self.start_step) / (self.end_step - self.start_step)
        # Cubic: s(t) = target * (1 - (1 - progress)^3)
        return self.target_sparsity * (1.0 - (1.0 - progress) ** 3)

    # ------------------------------------------------------------------
    # Saliency update
    # ------------------------------------------------------------------

    def update_saliency(self) -> None:
        """
        Update per-weight saliency EMA using the current weight gradients.
        Must be called AFTER backward() and BEFORE optimizer.zero_grad().
        """
        α = self.ema_decay
        for i, layer in enumerate(self.model.layers):
            w = layer.W.data
            g = layer.W.grad if layer.W.grad is not None else np.zeros_like(w)
            mask = layer.W._mask if layer.W._mask is not None else np.ones_like(w, dtype=bool)

            # Saliency for alive weights: |w * grad|
            saliency_now = np.abs(w * g)

            # For pruned weights (w=0), use |grad| as revival signal
            revival_signal = np.abs(g) * (~mask)
            saliency_now = saliency_now + revival_signal

            self._saliency[i] = α * self._saliency[i] + (1.0 - α) * saliency_now

    # ------------------------------------------------------------------
    # Pruning step
    # ------------------------------------------------------------------

    def maybe_prune(self, step: int) -> bool:
        """
        Check if we should prune at this step. If so, update masks.
        Returns True if masks were updated.
        """
        if step < self.start_step:
            return False
        if (step - self.start_step) % self.prune_freq != 0:
            return False

        target_s = self._target_sparsity_at(step)
        self._apply_sparsity(target_s)
        return True

    def _apply_sparsity(self, target_sparsity: float) -> None:
        """
        Set masks so that exactly *target_sparsity* fraction of weights are zero,
        selecting by saliency (keep highest-saliency connections alive).
        """
        total = count_total(self.model)
        n_to_keep = max(1, int(total * (1.0 - target_sparsity)))

        # Collect saliency scores with layer index and flat index
        all_scores = np.concatenate([s.ravel() for s in self._saliency])

        # Global threshold: keep top n_to_keep by saliency
        if n_to_keep >= len(all_scores):
            # Nothing to prune
            return
        threshold = np.partition(all_scores, len(all_scores) - n_to_keep)[
            len(all_scores) - n_to_keep
        ]

        # Apply masks layer by layer
        offset = 0
        for i, layer in enumerate(self.model.layers):
            n = layer.W.data.size
            layer_saliency = self._saliency[i]

            # Alive if saliency >= threshold
            new_mask = layer_saliency >= threshold

            if self.allow_regrowth:
                # Revival: pruned weights with high saliency can come back
                # We revive the top regrowth_factor fraction of currently pruned weights
                current_mask = layer.W._mask if layer.W._mask is not None \
                    else np.ones_like(layer.W.data, dtype=bool)
                pruned = ~current_mask
                n_pruned = pruned.sum()
                if n_pruned > 0:
                    n_revive = max(0, int(n_pruned * self.regrowth_factor))
                    if n_revive > 0:
                        pruned_saliency = layer_saliency * pruned
                        revive_threshold = np.partition(
                            pruned_saliency.ravel(), -n_revive
                        )[-n_revive]
                        revived = (pruned_saliency >= revive_threshold) & pruned
                        new_mask = new_mask | revived

            layer.W.set_mask(new_mask)
            offset += n


class MagnitudePruner:
    """
    Baseline: prune by weight magnitude only (|w|).
    Used for the Part 4 comparison against saliency pruning.
    """

    def __init__(
        self,
        model: MLP,
        target_sparsity: float = 0.90,
        start_step: int = 100,
        end_step: int = 2000,
        prune_freq: int = 50,
    ):
        self.model = model
        self.target_sparsity = target_sparsity
        self.start_step = start_step
        self.end_step = end_step
        self.prune_freq = prune_freq

    def _target_sparsity_at(self, step: int) -> float:
        if step <= self.start_step:
            return 0.0
        if step >= self.end_step:
            return self.target_sparsity
        progress = (step - self.start_step) / (self.end_step - self.start_step)
        return self.target_sparsity * (1.0 - (1.0 - progress) ** 3)

    def update_saliency(self) -> None:
        pass  # No saliency needed for magnitude pruning

    def maybe_prune(self, step: int) -> bool:
        if step < self.start_step:
            return False
        if (step - self.start_step) % self.prune_freq != 0:
            return False
        target_s = self._target_sparsity_at(step)
        self._apply_sparsity(target_s)
        return True

    def _apply_sparsity(self, target_sparsity: float) -> None:
        total = count_total(self.model)
        n_to_keep = max(1, int(total * (1.0 - target_sparsity)))
        all_mags = np.concatenate([
            np.abs(layer.W.data).ravel() for layer in self.model.layers
        ])
        if n_to_keep >= len(all_mags):
            return
        threshold = np.partition(all_mags, len(all_mags) - n_to_keep)[
            len(all_mags) - n_to_keep
        ]
        for layer in self.model.layers:
            new_mask = np.abs(layer.W.data) >= threshold
            layer.W.set_mask(new_mask)