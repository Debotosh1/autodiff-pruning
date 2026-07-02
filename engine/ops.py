"""
Differentiable primitive operations.
Each function returns a new Tensor whose _backward_fn propagates gradients
to its parents.
"""
from __future__ import annotations
import numpy as np
from engine.tensor import Tensor, _unbroadcast
from typing import Union

Numeric = Union[Tensor, float, int, np.ndarray]


def _ensure(x: Numeric) -> Tensor:
    if isinstance(x, Tensor):
        return x
    return Tensor(x)


# ------------------------------------------------------------------
# Element-wise arithmetic
# ------------------------------------------------------------------

def add(a: Numeric, b: Numeric) -> Tensor:
    a, b = _ensure(a), _ensure(b)
    out = Tensor(a.data + b.data, _parents=(a, b), _op="add")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(g)
        b.accumulate_grad(g)

    out._backward_fn = _backward
    return out


def sub(a: Numeric, b: Numeric) -> Tensor:
    a, b = _ensure(a), _ensure(b)
    out = Tensor(a.data - b.data, _parents=(a, b), _op="sub")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(g)
        b.accumulate_grad(-g)

    out._backward_fn = _backward
    return out


def mul(a: Numeric, b: Numeric) -> Tensor:
    a, b = _ensure(a), _ensure(b)
    out = Tensor(a.data * b.data, _parents=(a, b), _op="mul")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(g * b.data)
        b.accumulate_grad(g * a.data)

    out._backward_fn = _backward
    return out


def div(a: Numeric, b: Numeric) -> Tensor:
    a, b = _ensure(a), _ensure(b)
    out = Tensor(a.data / b.data, _parents=(a, b), _op="div")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(g / b.data)
        b.accumulate_grad(-g * a.data / (b.data ** 2))

    out._backward_fn = _backward
    return out


def neg(a: Numeric) -> Tensor:
    a = _ensure(a)
    out = Tensor(-a.data, _parents=(a,), _op="neg")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(-g)

    out._backward_fn = _backward
    return out


def pow_scalar(a: Numeric, exp: float) -> Tensor:
    """Element-wise a**exp where exp is a Python float."""
    a = _ensure(a)
    out = Tensor(a.data ** exp, _parents=(a,), _op="pow")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(g * exp * (a.data ** (exp - 1)))

    out._backward_fn = _backward
    return out


# ------------------------------------------------------------------
# Matrix multiplication
# ------------------------------------------------------------------

def matmul(a: Numeric, b: Numeric) -> Tensor:
    """
    General matrix multiply. Supports (N,D)@(D,M) and batched cases.
    Backward:
      dA = dOut @ B^T
      dB = A^T @ dOut
    """
    a, b = _ensure(a), _ensure(b)
    out = Tensor(a.data @ b.data, _parents=(a, b), _op="matmul")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(g @ b.data.T)
        b.accumulate_grad(a.data.T @ g)

    out._backward_fn = _backward
    return out


def transpose(a: Numeric) -> Tensor:
    a = _ensure(a)
    out = Tensor(a.data.T, _parents=(a,), _op="T")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(g.T)

    out._backward_fn = _backward
    return out


# ------------------------------------------------------------------
# Reductions
# ------------------------------------------------------------------

def reduce_sum(a: Numeric, axis=None, keepdims: bool = False) -> Tensor:
    a = _ensure(a)
    out = Tensor(a.data.sum(axis=axis, keepdims=keepdims), _parents=(a,), _op="sum")

    def _backward():
        g = out.grad if out.grad is not None else np.ones_like(out.data)
        # Restore summed axes via broadcast
        grad_a = np.broadcast_to(
            g if keepdims else np.expand_dims(g, axis=axis) if axis is not None else g,
            a.data.shape,
        ).copy()
        a.accumulate_grad(grad_a)

    out._backward_fn = _backward
    return out


def reduce_mean(a: Numeric, axis=None, keepdims: bool = False) -> Tensor:
    a = _ensure(a)
    n = a.data.size if axis is None else a.data.shape[axis]
    out = Tensor(a.data.mean(axis=axis, keepdims=keepdims), _parents=(a,), _op="mean")

    def _backward():
        g = out.grad if out.grad is not None else np.ones_like(out.data)
        grad_a = np.broadcast_to(
            g if keepdims else np.expand_dims(g, axis=axis) if axis is not None else g,
            a.data.shape,
        ).copy()
        a.accumulate_grad(grad_a / n)

    out._backward_fn = _backward
    return out


# ------------------------------------------------------------------
# Convenience: operator overloads on Tensor
# ------------------------------------------------------------------

Tensor.__add__  = lambda self, other: add(self, other)
Tensor.__radd__ = lambda self, other: add(other, self)
Tensor.__sub__  = lambda self, other: sub(self, other)
Tensor.__rsub__ = lambda self, other: sub(other, self)
Tensor.__mul__  = lambda self, other: mul(self, other)
Tensor.__rmul__ = lambda self, other: mul(other, self)
Tensor.__truediv__ = lambda self, other: div(self, other)
Tensor.__rtruediv__ = lambda self, other: div(other, self)
Tensor.__neg__  = lambda self: neg(self)
Tensor.__pow__  = lambda self, exp: pow_scalar(self, exp)
Tensor.__matmul__ = lambda self, other: matmul(self, other)