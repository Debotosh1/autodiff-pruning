"""
Fashion-MNIST data loader.

Uses sklearn ONLY to fetch the dataset (permitted by challenge rules).
All preprocessing, splitting, and batching is done in pure NumPy.
"""
from __future__ import annotations
import numpy as np
from typing import Tuple, Iterator


def load_fashion_mnist(
    n_train: int = 5600,
    n_test: int = 1400,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load Fashion-MNIST via sklearn (dataset fetch only — no training).

    Returns
    -------
    X_train, y_train, X_test, y_test — all NumPy arrays.
    X is float64 in [0, 1], y is int64 in [0, 9].
    """
    # sklearn used ONLY for dataset loading, as stated in README.
    from sklearn.datasets import fetch_openml

    fmnist = fetch_openml("Fashion-MNIST", version=1, as_frame=False, parser="liac-arff")
    X = fmnist.data.astype(np.float64) / 255.0   # (70000, 784)
    y = fmnist.target.astype(np.int64)            # (70000,)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    train_idx = idx[:n_train]
    test_idx  = idx[n_train: n_train + n_test]

    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


def load_fashion_mnist_csv(
    csv_path: str,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load from a local CSV file (first column = label, rest = pixels).
    Falls back to this when sklearn fetch is unavailable.
    """
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    y = data[:, 0].astype(np.int64)
    X = data[:, 1:].astype(np.float64) / 255.0

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_fraction)
    test_idx  = idx[:n_test]
    train_idx = idx[n_test:]

    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


class DataLoader:
    """
    Mini-batch iterator over (X, y) NumPy arrays.

    Parameters
    ----------
    X         : feature array (N, D)
    y         : label array (N,)
    batch_size: samples per batch
    shuffle   : whether to shuffle before each epoch
    seed      : random seed for shuffle
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 64,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        N = len(self.X)
        idx = np.arange(N)
        if self.shuffle:
            self.rng.shuffle(idx)
        for start in range(0, N, self.batch_size):
            end = min(start + self.batch_size, N)
            batch_idx = idx[start:end]
            yield self.X[batch_idx], self.y[batch_idx]

    def __len__(self) -> int:
        import math
        return math.ceil(len(self.X) / self.batch_size)