"""
Linear layer: out = X @ W^T + b

Weight initialization: Kaiming (He) uniform for ReLU networks.
  - Variance = 2 / fan_in  →  uniform in [-sqrt(6/fan_in), sqrt(6/fan_in)]

For tanh/sigmoid, Xavier uniform is also provided.
"""
from __future__ import annotations
import numpy as np
from engine.tensor import Tensor
from engine.ops import matmul, add


class Linear:
    """
    Fully-connected layer.

    Parameters
    ----------
    in_features  : input dimension D
    out_features : output dimension M
    bias         : whether to include a bias term
    init         : 'kaiming' (default, for ReLU) or 'xavier'
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        init: str = "kaiming",
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias

        # Weight: (out_features, in_features) so out = X @ W.T
        if init == "kaiming":
            bound = np.sqrt(6.0 / in_features)
        else:  # xavier
            bound = np.sqrt(6.0 / (in_features + out_features))

        w_data = np.random.uniform(-bound, bound, (out_features, in_features))
        self.W = Tensor(w_data, requires_grad=True)
        self.W._op = "param_W"

        if bias:
            self.b = Tensor(np.zeros(out_features), requires_grad=True)
            self.b._op = "param_b"
        else:
            self.b = None

    # ------------------------------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        """
        x : (N, in_features)
        Returns (N, out_features)

        The mask is applied to W before the forward pass, so pruned weights
        contribute exactly zero. The backward pass then naturally yields
        zero gradients for masked-out entries (since W * mask = 0 in the
        forward path, and accumulate_grad applies the mask again for safety).
        """
        self.W.apply_mask()          # zero pruned weights in-place
        out = matmul(x, self.W.T)    # (N, in_features) @ (in_features, out_features)
        if self.b is not None:
            out = add(out, self.b)   # broadcast (N, out_features) + (out_features,)
        return out

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def parameters(self):
        params = [self.W]
        if self.b is not None:
            params.append(self.b)
        return params

    def sparsity(self) -> float:
        """Fraction of weights that are masked out (pruned)."""
        if self.W._mask is None:
            return 0.0
        return 1.0 - self.W._mask.mean()