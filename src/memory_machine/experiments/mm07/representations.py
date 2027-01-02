"""Reproducible fixed-sparsity binary memory representations."""
from __future__ import annotations
import numbers
import numpy as np
from numpy.typing import NDArray

BinaryMatrix = NDArray[np.uint8]


def _validate_positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer.")
    if value < 1:
        raise ValueError(f"{name} must be at least 1.")


def _validate_seed(seed: int | None) -> None:
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, numbers.Integral)
    ):
        raise TypeError("seed must be an integer or None.")


def generate_binary_representations(
    n_memories: int,
    n_units: int,
    n_active: int,
    seed: int | None = None,
) -> BinaryMatrix:
    """Generate independent rows with exactly n_active active units each."""
    _validate_positive_integer("n_memories", n_memories)
    _validate_positive_integer("n_units", n_units)
    _validate_positive_integer("n_active", n_active)
    if n_active > n_units:
        raise ValueError("n_active cannot exceed n_units.")
    _validate_seed(seed)

    rng = np.random.default_rng(seed)
    patterns = np.zeros((n_memories, n_units), dtype=np.uint8)
    for row in range(n_memories):
        patterns[row, rng.choice(n_units, size=n_active, replace=False)] = 1
    return patterns


def generate_pair_with_overlap(
    n_units: int,
    n_active: int,
    n_shared: int,
    seed: int | None = None,
) -> BinaryMatrix:
    """Generate two fixed-sparsity patterns sharing exactly n_shared units."""
    _validate_positive_integer("n_units", n_units)
    _validate_positive_integer("n_active", n_active)
    if isinstance(n_shared, bool) or not isinstance(n_shared, numbers.Integral):
        raise TypeError("n_shared must be an integer.")
    if n_active > n_units:
        raise ValueError("n_active cannot exceed n_units.")
    if not 0 <= n_shared <= n_active:
        raise ValueError("n_shared must be between 0 and n_active.")
    if 2 * n_active - n_shared > n_units:
        raise ValueError("Requested overlap is infeasible for n_units.")
    _validate_seed(seed)

    rng = np.random.default_rng(seed)
    shared = rng.choice(n_units, size=n_shared, replace=False)
    available = np.setdiff1d(np.arange(n_units), shared)
    exclusive = rng.choice(
        available, size=2 * (n_active - n_shared), replace=False
    )
    split = n_active - n_shared

    pair = np.zeros((2, n_units), dtype=np.uint8)
    pair[0, np.concatenate((shared, exclusive[:split]))] = 1
    pair[1, np.concatenate((shared, exclusive[split:]))] = 1
    return pair
