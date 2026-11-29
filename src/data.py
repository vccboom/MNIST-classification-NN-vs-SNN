"""MNIST loading utilities.

Images are scaled to [0, 1] and flattened to 784-dimensional vectors, exactly as
in the thesis experiments (60,000 training / 10,000 test images).
"""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

NUM_INPUTS = 28 * 28
NUM_CLASSES = 10


def load_mnist(root: str = "data"):
    """Download MNIST (if needed) and return ``(X_train, y_train, X_test, y_test)``.

    ``X`` tensors are ``float32`` with shape ``[N, 784]`` and values in ``[0, 1]``.
    """
    root = Path(root)
    train = datasets.MNIST(root=root, train=True, download=True)
    test = datasets.MNIST(root=root, train=False, download=True)

    X_train = train.data.float().div(255.0).view(-1, NUM_INPUTS)
    X_test = test.data.float().div(255.0).view(-1, NUM_INPUTS)
    return X_train, train.targets, X_test, test.targets


def make_loaders(batch_size: int = 500, root: str = "data", generator: torch.Generator = None):
    """Return ``(train_loader, test_loader)`` built from :func:`load_mnist`."""
    X_train, y_train, X_test, y_test = load_mnist(root)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True, generator=generator
    )
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
