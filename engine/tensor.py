"""
Tensor: wraps a NumPy array, tracks a computation graph, accumulates gradients.
"""
from __future__ import annotations
import numpy as np
from typing import Optional, Tuple, Set, List, Callable


class Tensor:
    """
    A node in the reverse-mode autodiff computation graph.

    Parameters
    ----------
    data      : array-like — the forward value.
    requires_grad : whether to track gradients for this tensor.
    _parents  : parent Tensors in the graph (set by ops, not by users).
    _op       : string label for the operation that created this tensor.
    """

    def __init__(
        self,
        data,
        requires_grad: bool = False,
        _parents: Tuple["Tensor", ...] = (),
        _op: str = "",
    ):
        if isinstance(data, Tensor):
            data = data.data
        self.data: np.ndarray = np.array(data, dtype=np.float64)
        # Propagate requires_grad through the graph: if any parent requires grad,
        # this node does too (so gradients can flow back through it).
        self.requires_grad: bool = requires_grad or any(
            p.requires_grad for p in _parents
        )
        self.grad: Optional[np.ndarray] = None

        # Computation graph bookkeeping
        self._parents: Tuple[Tensor, ...] = _parents
        self._op: str = _op
        # backward_fn is set by each op; it propagates grad to parents.
        self._backward_fn: Callable[[], None] = lambda: None

        # Mask support: True = weight alive, False = pruned.
        # None means "not a masked parameter" — regular tensor.
        self._mask: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Mask helpers
    # ------------------------------------------------------------------

    def apply_mask(self) -> None:
        """Zero out data entries where mask is False. Called before forward."""
        if self._mask is not None:
            self.data = self.data * self._mask

    def set_mask(self, mask: np.ndarray) -> None:
        """Attach a boolean mask (same shape as data) to this parameter."""
        assert mask.shape == self.data.shape, (
            f"Mask shape {mask.shape} != data shape {self.data.shape}"
        )
        self._mask = mask.astype(bool)
        self.apply_mask()

    # ------------------------------------------------------------------
    # Gradient accumulation
    # ------------------------------------------------------------------

    def zero_grad(self) -> None:
        self.grad = None

    def accumulate_grad(self, incoming: np.ndarray) -> None:
        """
        Add *incoming* to self.grad.

        MASK SEMANTICS (see DESIGN.md):
        - Pruned weights (mask==False) receive a gradient of exactly zero.
          This keeps the gradient computation honest: the weight contributed
          zero to the forward pass, so it contributes zero to any loss change.
        - We zero out gradients AFTER accumulation (not before) so that the
          backward graph doesn't need to know about masks.
        """
        if not self.requires_grad:
            return
        # Broadcast reduction: if grad is smaller than incoming, sum over
        # the leading broadcast axes to match self.data.shape.
        g = _unbroadcast(incoming, self.data.shape)
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad = self.grad + g
        # Apply mask: pruned weights get zero gradient.
        if self._mask is not None:
            self.grad = self.grad * self._mask

    # ------------------------------------------------------------------
    # Backward
    # ------------------------------------------------------------------

    def backward(self, grad: Optional[np.ndarray] = None) -> None:
        """
        Run reverse-mode autodiff from this tensor.

        Parameters
        ----------
        grad : upstream gradient. Defaults to ones (scalar loss assumed).
        """
        if grad is None:
            grad = np.ones_like(self.data)

        # Topological sort — visit each node once.
        topo: List[Tensor] = []
        visited: Set[int] = set()

        def build_topo(t: Tensor) -> None:
            if id(t) not in visited:
                visited.add(id(t))
                for p in t._parents:
                    build_topo(p)
                topo.append(t)

        build_topo(self)

        # Seed gradient at the output node.
        self.grad = grad

        # Back-propagate in reverse topological order.
        for node in reversed(topo):
            node._backward_fn()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def T(self) -> "Tensor":
        from engine.ops import transpose
        return transpose(self)

    def __repr__(self) -> str:
        grad_str = ", grad_fn=" + self._op if self._op else ""
        return f"Tensor({self.data}{grad_str})"


# ------------------------------------------------------------------
# Utility: undo NumPy broadcasting in backward pass
# ------------------------------------------------------------------

def _unbroadcast(g: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """
    Sum *g* over axes that were broadcast to produce the current shape,
    so the result matches *target_shape*.

    This is the correct way to handle the (N, D) + (D,) → (N, D) pattern:
    the bias gets gradient summed over the batch axis.
    """
    if g.shape == target_shape:
        return g

    # Pad target_shape with leading 1s to match g.ndim
    ndim_diff = g.ndim - len(target_shape)
    padded = (1,) * ndim_diff + target_shape

    # Sum over axes where target was 1 (broadcast axes)
    axes_to_sum = tuple(
        i for i, (gs, ts) in enumerate(zip(g.shape, padded)) if ts == 1
    )
    if axes_to_sum:
        g = g.sum(axis=axes_to_sum, keepdims=True)

    # Remove the leading axes we padded
    if ndim_diff > 0:
        g = g.reshape(target_shape)
    else:
        g = g.reshape(target_shape)

    return g