"""
Numerically stable softmax cross-entropy loss.

We fuse softmax + cross-entropy into one op to avoid cancellation errors
when computing log(softmax(x)) naively.

Forward:
    logits : (N, C)
    labels : (N,) integer class indices

    shifted  = logits - max(logits, axis=1, keepdims=True)
    log_sum  = log(sum(exp(shifted), axis=1))
    log_prob = shifted - log_sum[:, None]         # log-softmax
    loss     = mean(-log_prob[range(N), labels])

Backward (derived):
    d loss / d logits[i,j] = (softmax[i,j] - 1_{j==y_i}) / N

This is the correct gradient for the fused op and is well-known to be
numerically superior to computing softmax then log separately.
"""
from __future__ import annotations
import numpy as np
from engine.tensor import Tensor


def softmax_cross_entropy(logits: Tensor, labels: np.ndarray) -> Tensor:
    """
    Parameters
    ----------
    logits : Tensor of shape (N, C)
    labels : np.ndarray of shape (N,), integer class indices in [0, C)

    Returns
    -------
    Tensor — scalar mean cross-entropy loss.
    """
    assert logits.ndim == 2, "logits must be (N, C)"
    N, C = logits.data.shape
    labels = np.asarray(labels, dtype=np.int64)

    # Numerically stable log-softmax
    shifted = logits.data - logits.data.max(axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    sum_exp = exp_s.sum(axis=1, keepdims=True)
    log_softmax = shifted - np.log(sum_exp)            # (N, C)
    softmax_probs = exp_s / sum_exp                    # (N, C) — save for backward

    # Loss: mean negative log-probability at the true class
    loss_val = -log_softmax[np.arange(N), labels].mean()

    out = Tensor(loss_val, _parents=(logits,), _op="softmax_xent")

    def _backward():
        g = out.grad if out.grad is not None else np.ones(())
        # Gradient of mean cross-entropy w.r.t. logits:
        # dL/d_logit[i,j] = (softmax[i,j] - 1_{j==y_i}) / N
        d_logits = softmax_probs.copy()
        d_logits[np.arange(N), labels] -= 1.0
        d_logits /= N
        logits.accumulate_grad(float(g) * d_logits)

    out._backward_fn = _backward
    return out


def softmax(logits: Tensor) -> Tensor:
    """
    Stand-alone softmax (for inference / accuracy computation).
    Returns probabilities as a Tensor — also differentiable if needed.
    """
    shifted = logits.data - logits.data.max(axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    probs = exp_s / exp_s.sum(axis=-1, keepdims=True)
    out = Tensor(probs, _parents=(logits,), _op="softmax")

    def _backward():
        g = out.grad if out.grad is not None else np.zeros_like(out.data)
        # Jacobian-vector product for softmax:
        # d_in[i] = p[i] * (g[i] - sum_j(p[j]*g[j]))
        dot = (g * probs).sum(axis=-1, keepdims=True)
        logits.accumulate_grad(probs * (g - dot))

    out._backward_fn = _backward
    return out