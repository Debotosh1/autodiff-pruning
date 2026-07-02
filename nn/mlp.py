"""
Multi-layer perceptron composed of Linear layers and a chosen activation.
"""
from __future__ import annotations
import numpy as np
from engine.tensor import Tensor
from engine.activations import relu, tanh, sigmoid, gelu
from nn.linear import Linear
from typing import List, Tuple


_ACTIVATIONS = {
    "relu": relu,
    "tanh": tanh,
    "sigmoid": sigmoid,
    "gelu": gelu,
}


class MLP:
    """
    A fully-connected network.

    Parameters
    ----------
    layer_sizes : list of ints, e.g. [784, 256, 128, 10]
                  First element = input dim, last = number of classes.
    activation  : 'relu' | 'tanh' | 'sigmoid' | 'gelu'
    """

    def __init__(
        self,
        layer_sizes: List[int],
        activation: str = "relu",
    ):
        assert len(layer_sizes) >= 2
        self.activation_fn = _ACTIVATIONS[activation]
        self.layers: List[Linear] = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(
                Linear(layer_sizes[i], layer_sizes[i + 1], init="kaiming")
            )

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass. Activation is applied after every layer except the last
        (logits are returned for use with softmax_cross_entropy).
        """
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:   # no activation on output layer
                h = self.activation_fn(h)
        return h

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def total_weights(self) -> int:
        return sum(layer.W.data.size for layer in self.layers)

    def active_weights(self) -> int:
        total = 0
        for layer in self.layers:
            if layer.W._mask is None:
                total += layer.W.data.size
            else:
                total += int(layer.W._mask.sum())
        return total

    def overall_sparsity(self) -> float:
        tw = self.total_weights()
        if tw == 0:
            return 0.0
        return 1.0 - self.active_weights() / tw

    def layer_sparsities(self) -> List[float]:
        return [l.sparsity() for l in self.layers]