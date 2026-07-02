"""
Masking utilities for structured sparsity.

A mask is a boolean NumPy array with the same shape as a weight tensor.
True  = connection alive
False = connection pruned (weight forced to zero)
"""
from __future__ import annotations
import numpy as np
from nn.mlp import MLP
from typing import List, Optional


def initialize_masks(model: MLP) -> None:
    """Create all-True masks for every weight in the model."""
    for layer in model.layers:
        layer.W.set_mask(np.ones_like(layer.W.data, dtype=bool))


def apply_masks(model: MLP) -> None:
    """Force pruned weights to exactly zero. Call after each optimizer step."""
    for layer in model.layers:
        layer.W.apply_mask()


def set_global_sparsity(model: MLP, sparsity: float, criterion: str = "magnitude") -> None:
    """
    Globally prune the model to *sparsity* fraction of total weights,
    choosing which connections to drop based on *criterion*.

    NOTE: This is exposed for magnitude-only baseline comparison (Part 4).
    The main training loop uses the importance-based criterion in pruning.py.
    """
    if criterion != "magnitude":
        raise ValueError("Use pruning.py for importance-based pruning.")

    all_weights = np.concatenate(
        [layer.W.data.ravel() for layer in model.layers]
    )
    threshold = np.percentile(np.abs(all_weights), sparsity * 100)
    for layer in model.layers:
        new_mask = np.abs(layer.W.data) >= threshold
        # Preserve already-pruned entries (do not revive)
        if layer.W._mask is not None:
            new_mask = new_mask & layer.W._mask
        layer.W.set_mask(new_mask)


def count_active(model: MLP) -> int:
    return sum(
        int(layer.W._mask.sum()) if layer.W._mask is not None else layer.W.data.size
        for layer in model.layers
    )


def count_total(model: MLP) -> int:
    return sum(layer.W.data.size for layer in model.layers)


def achieved_sparsity(model: MLP) -> float:
    total = count_total(model)
    if total == 0:
        return 0.0
    return 1.0 - count_active(model) / total