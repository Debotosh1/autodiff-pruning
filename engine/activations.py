"""
Non-linear activation functions, each differentiable through the autodiff engine.
"""
from __future__ import annotations
import numpy as np
from engine.tensor import Tensor


def relu(a: Tensor) -> Tensor:
    mask = (a.data > 0).astype(np.float64)
    out = Tensor(a.data * mask, _parents=(a,), _op="relu")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(g * mask)

    out._backward_fn = _backward
    return out


def tanh(a: Tensor) -> Tensor:
    t = np.tanh(a.data)
    out = Tensor(t, _parents=(a,), _op="tanh")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(g * (1.0 - t ** 2))

    out._backward_fn = _backward
    return out


def sigmoid(a: Tensor) -> Tensor:
    # Numerically stable sigmoid
    s = np.where(
        a.data >= 0,
        1.0 / (1.0 + np.exp(-a.data)),
        np.exp(a.data) / (1.0 + np.exp(a.data)),
    )
    out = Tensor(s, _parents=(a,), _op="sigmoid")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        a.accumulate_grad(g * s * (1.0 - s))

    out._backward_fn = _backward
    return out


def gelu(a: Tensor) -> Tensor:
    """
    GELU(x) = x * Phi(x)  where Phi is the standard normal CDF.
    Approximation: GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    Derivative is computed from the tanh approximation analytically.
    """
    c = np.sqrt(2.0 / np.pi)
    inner = c * (a.data + 0.044715 * a.data ** 3)
    t = np.tanh(inner)
    gelu_val = 0.5 * a.data * (1.0 + t)
    out = Tensor(gelu_val, _parents=(a,), _op="gelu")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        # d/dx GELU(x) = 0.5*(1+t) + 0.5*x*(1-t^2)*c*(1 + 3*0.044715*x^2)
        dtanh_dx = (1.0 - t ** 2) * c * (1.0 + 3.0 * 0.044715 * a.data ** 2)
        dgelu_dx = 0.5 * (1.0 + t) + 0.5 * a.data * dtanh_dx
        a.accumulate_grad(g * dgelu_dx)

    out._backward_fn = _backward
    return out