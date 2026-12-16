from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray

BinaryPattern = NDArray[np.bool_]

@dataclass(frozen=True, slots=True)
class AssociativeRetrieval:
    pattern: BinaryPattern
    converged: bool
    sweeps: int
    energy_history: tuple[float, ...]

class HopfieldNetwork:
    """Classical Hebbian associative memory; a computational baseline only."""
    def __init__(self, *, max_sweeps: int = 100) -> None:
        if isinstance(max_sweeps, bool) or not isinstance(max_sweeps, int):
            raise TypeError("max_sweeps must be an integer")
        if max_sweeps < 1:
            raise ValueError("max_sweeps must be positive")
        self.max_sweeps = max_sweeps
        self._weights: NDArray[np.float64] | None = None
        self._dimension: int | None = None
        self._n_memories = 0

    @property
    def dimension(self) -> int | None:
        return self._dimension

    @property
    def n_memories(self) -> int:
        return self._n_memories

    @property
    def weights(self) -> NDArray[np.float64]:
        if self._weights is None:
            raise RuntimeError("network has not been trained")
        return self._weights.copy()

    def fit(self, memories: ArrayLike) -> "HopfieldNetwork":
        values = np.asarray(memories)
        if values.dtype != np.bool_:
            raise TypeError("memories must have boolean dtype")
        if values.ndim != 2:
            raise ValueError("memories must be a two-dimensional array")
        if values.shape[0] < 1 or values.shape[1] < 2:
            raise ValueError("memories must contain at least one pattern and two features")
        if np.unique(values, axis=0).shape[0] != values.shape[0]:
            raise ValueError("memories must be unique")
        bipolar = np.where(values, 1.0, -1.0)
        weights = bipolar.T @ bipolar / values.shape[1]
        np.fill_diagonal(weights, 0.0)
        self._weights = weights
        self._dimension = int(values.shape[1])
        self._n_memories = int(values.shape[0])
        return self

    def energy(self, state: ArrayLike) -> float:
        vector = self._validate_binary(state, "state")
        self._require_fitted(vector.size)
        bipolar = np.where(vector, 1.0, -1.0)
        return float(-0.5 * bipolar @ self._weights @ bipolar)

    def retrieve(self, cue: ArrayLike, *, clamp_mask: ArrayLike | None = None, seed: int = 0) -> AssociativeRetrieval:
        """Settle a cue; True clamp positions are observed and remain fixed.

        Use an observed-feature mask for missing-feature cues. Leave clamp_mask
        unset for substitution/noisy cues so every position may update.
        """
        values = self._validate_binary(cue, "cue")
        self._require_fitted(values.size)
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("seed must be an integer")
        if clamp_mask is None:
            clamp = np.zeros(values.size, dtype=np.bool_)
        else:
            clamp = np.asarray(clamp_mask)
            if clamp.dtype != np.bool_ or clamp.ndim != 1:
                raise TypeError("clamp_mask must be a one-dimensional boolean array")
            if clamp.size != values.size:
                raise ValueError("clamp_mask must match cue dimension")
            clamp = clamp.copy()
        state = np.where(values, 1.0, -1.0)
        rng = np.random.default_rng(int(seed))
        history = [self._energy_bipolar(state)]
        converged = False
        completed_sweeps = 0
        for sweep in range(1, self.max_sweeps + 1):
            changed = False
            for index in rng.permutation(values.size):
                if clamp[index]:
                    continue
                activation = float(self._weights[index] @ state)
                updated = 1.0 if activation > 0 else (-1.0 if activation < 0 else state[index])
                if updated != state[index]:
                    state[index] = updated
                    changed = True
            completed_sweeps = sweep
            history.append(self._energy_bipolar(state))
            if not changed:
                converged = True
                break
        result = (state > 0).astype(np.bool_)
        result.setflags(write=False)
        return AssociativeRetrieval(result, converged, completed_sweeps, tuple(history))

    def _energy_bipolar(self, state: NDArray[np.float64]) -> float:
        return float(-0.5 * state @ self._weights @ state)

    @staticmethod
    def _validate_binary(values: ArrayLike, name: str) -> BinaryPattern:
        array = np.asarray(values)
        if array.dtype != np.bool_:
            raise TypeError(f"{name} must have boolean dtype")
        if array.ndim != 1 or array.size == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional array")
        return array.copy()

    def _require_fitted(self, dimension: int) -> None:
        if self._weights is None:
            raise RuntimeError("network has not been trained")
        if dimension != self._dimension:
            raise ValueError(f"input has dimension {dimension}; network dimension is {self._dimension}")
