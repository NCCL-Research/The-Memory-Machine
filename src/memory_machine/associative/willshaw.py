"""Binary Willshaw-style associative memory.

The original Willshaw, Buneman, and Longuet-Higgins network stores
input/output feature co-occurrences with binary synapses and thresholded
retrieval. This module implements the auto-associative special case in which
each stored input pattern is paired with itself.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

BinaryPattern = NDArray[np.bool_]


class WillshawAssociativeMemory:
    """One-shot binary associative net with a separate input/output layer."""

    def __init__(self, n_features: int | None = None) -> None:
        if n_features is not None:
            if isinstance(n_features, bool) or not isinstance(n_features, (int, np.integer)):
                raise TypeError("n_features must be an integer")
            if n_features < 1:
                raise ValueError("n_features must be positive")
        self._n_features = int(n_features) if n_features is not None else None
        self._weights: NDArray[np.bool_] | None = None
        self._n_patterns = 0

    @staticmethod
    def _validate_patterns(patterns: ArrayLike) -> NDArray[np.bool_]:
        values = np.asarray(patterns)
        if values.ndim != 2:
            raise ValueError("patterns must be a two-dimensional array")
        if values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("patterns must have at least one pattern and one feature")
        if values.dtype != np.bool_:
            raise TypeError("patterns must have boolean dtype")
        return values.copy()

    def fit(self, patterns: ArrayLike) -> "WillshawAssociativeMemory":
        """Store all within-pattern input/output feature co-occurrences."""
        values = self._validate_patterns(patterns)
        if self._n_features is not None and values.shape[1] != self._n_features:
            raise ValueError(
                f"patterns have {values.shape[1]} features; expected {self._n_features}"
            )
        n_features = int(values.shape[1])
        numeric = values.astype(np.int32)
        weights = (numeric.T @ numeric) > 0
        self._n_features = n_features
        self._weights = weights
        self._n_patterns = int(values.shape[0])
        return self

    @property
    def n_features(self) -> int | None:
        return self._n_features

    @property
    def n_patterns(self) -> int:
        return self._n_patterns

    @property
    def weights(self) -> NDArray[np.bool_]:
        """Return a copy of the learned binary synapse matrix."""
        if self._weights is None:
            raise RuntimeError("fit must be called before accessing weights")
        return self._weights.copy()

    def activation_scores(self, cue: ArrayLike) -> NDArray[np.int64]:
        """Count active cue-to-output synapses for every output feature."""
        if self._weights is None:
            raise RuntimeError("fit must be called before retrieval")
        values = np.asarray(cue)
        if values.ndim != 1 or values.dtype != np.bool_:
            raise TypeError("cue must be a one-dimensional boolean array")
        if values.size != self._weights.shape[0]:
            raise ValueError("cue dimensionality does not match stored patterns")
        # Summing only cue-selected rows avoids converting the full matrix
        # to an integer array on every retrieval.
        return self._weights[values].sum(axis=0, dtype=np.int64)

    def recall(self, cue: ArrayLike, *, threshold: int) -> BinaryPattern:
        """Return output features whose activation scores meet threshold."""
        if isinstance(threshold, bool) or not isinstance(threshold, (int, np.integer)):
            raise TypeError("threshold must be an integer")
        if threshold < 1:
            raise ValueError("threshold must be positive")
        return self.activation_scores(cue) >= int(threshold)
