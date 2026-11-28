"""Fixed binary encoders used by the proposed MM-01 comparison.

These are computational baselines, not biologically validated models.
Stochastic parameters are sampled once per encoder instance and then held fixed.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray

BinaryPattern = NDArray[np.bool_]


def _validate_dimensions(n_features: int, n_active: int) -> None:
    if isinstance(n_features, bool) or not isinstance(n_features, int):
        raise TypeError("n_features must be an integer")
    if isinstance(n_active, bool) or not isinstance(n_active, int):
        raise TypeError("n_active must be an integer")
    if n_features < 1:
        raise ValueError("n_features must be positive")
    if not 1 <= n_active <= n_features:
        raise ValueError("n_active must be between 1 and n_features")


def _validate_input(pattern: ArrayLike, n_features: int) -> BinaryPattern:
    value = np.asarray(pattern)
    if value.ndim != 1 or value.shape != (n_features,):
        raise ValueError(f"pattern must have shape ({n_features},)")
    if value.dtype != np.bool_:
        raise TypeError("pattern must have boolean dtype")
    return value


def _validate_batch(patterns: ArrayLike, n_features: int) -> BinaryPattern:
    values = np.asarray(patterns)
    if values.ndim != 2 or values.shape[1] != n_features:
        raise ValueError(f"patterns must have shape (n_patterns, {n_features})")
    if values.dtype != np.bool_:
        raise TypeError("patterns must have boolean dtype")
    return values


def _readonly_copy(values: np.ndarray) -> np.ndarray:
    result = np.array(values, copy=True)
    result.setflags(write=False)
    return result


def _make_rng(seed: int | None, rng: np.random.Generator | None) -> np.random.Generator:
    if (seed is None) == (rng is None):
        raise ValueError("supply exactly one of seed or rng")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("seed must be an integer")
        return np.random.default_rng(seed)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    return rng


@dataclass(frozen=True, slots=True)
class IdentityEncoder:
    """Return an exact copy of the input pattern."""
    n_features: int = 128

    def __post_init__(self) -> None:
        _validate_dimensions(self.n_features, 1)

    def transform(self, pattern: ArrayLike) -> BinaryPattern:
        return _validate_input(pattern, self.n_features).copy()

    def transform_batch(self, patterns: ArrayLike) -> BinaryPattern:
        return _validate_batch(patterns, self.n_features).copy()


class GaussianThresholdEncoder:
    """Dense Gaussian projection followed by a strict zero threshold.

    Inputs are centered by n_active / n_features. Weights have shape
    (n_features, n_features), with entries sampled from N(0, 1/n_features).
    """
    def __init__(
        self,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        n_features: int = 128,
        n_active: int = 16,
        weights: ArrayLike | None = None,
    ) -> None:
        _validate_dimensions(n_features, n_active)
        self.n_features = n_features
        self.n_active = n_active
        if weights is None:
            generator = _make_rng(seed, rng)
            matrix = generator.normal(
                loc=0.0,
                scale=1.0 / np.sqrt(n_features),
                size=(n_features, n_features),
            )
        else:
            if seed is not None or rng is not None:
                raise ValueError("provide weights or a random source, not both")
            matrix = np.asarray(weights, dtype=np.float64)
            if matrix.shape != (n_features, n_features):
                raise ValueError("weights must have shape (n_features, n_features)")
            if not np.all(np.isfinite(matrix)):
                raise ValueError("weights must contain only finite values")
        self.weights = _readonly_copy(matrix)

    def transform(self, pattern: ArrayLike) -> BinaryPattern:
        value = _validate_input(pattern, self.n_features)
        centered = value.astype(np.float64) - (self.n_active / self.n_features)
        scores = self.weights @ centered
        return np.asarray(scores > 0.0, dtype=np.bool_)

    def transform_batch(self, patterns: ArrayLike) -> BinaryPattern:
        values = _validate_batch(patterns, self.n_features)
        centered = values.astype(np.float64) - (self.n_active / self.n_features)
        return np.asarray(centered @ self.weights.T > 0.0, dtype=np.bool_)


class KWTAEncoder:
    """Apply the shared Gaussian scores and activate exactly k output units.

    Ties are resolved by lower output index first. Supplying the same weights
    as GaussianThresholdEncoder enables a paired activation-rule comparison.
    """
    def __init__(
        self,
        *,
        k: int = 16,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        n_features: int = 128,
        n_active: int = 16,
        weights: ArrayLike | None = None,
    ) -> None:
        _validate_dimensions(n_features, n_active)
        _validate_dimensions(n_features, k)
        self.n_features = n_features
        self.n_active = n_active
        self.k = k
        if weights is None:
            generator = _make_rng(seed, rng)
            matrix = generator.normal(
                loc=0.0,
                scale=1.0 / np.sqrt(n_features),
                size=(n_features, n_features),
            )
        else:
            if seed is not None or rng is not None:
                raise ValueError("provide weights or a random source, not both")
            matrix = np.asarray(weights, dtype=np.float64)
            if matrix.shape != (n_features, n_features):
                raise ValueError("weights must have shape (n_features, n_features)")
            if not np.all(np.isfinite(matrix)):
                raise ValueError("weights must contain only finite values")
        self.weights = _readonly_copy(matrix)

    def transform(self, pattern: ArrayLike) -> BinaryPattern:
        value = _validate_input(pattern, self.n_features)
        centered = value.astype(np.float64) - (self.n_active / self.n_features)
        scores = self.weights @ centered
        # lexsort uses the last key as primary: descending score, then index.
        indices = np.lexsort((np.arange(self.n_features), -scores))[: self.k]
        output = np.zeros(self.n_features, dtype=np.bool_)
        output[indices] = True
        return output

    def transform_batch(self, patterns: ArrayLike) -> BinaryPattern:
        values = _validate_batch(patterns, self.n_features)
        centered = values.astype(np.float64) - (self.n_active / self.n_features)
        scores = centered @ self.weights.T
        order = np.argsort(-scores, axis=1, kind="stable")[:, : self.k]
        output = np.zeros((len(values), self.n_features), dtype=np.bool_)
        rows = np.arange(len(values))[:, None]
        output[rows, order] = True
        return output


class RandomHashEncoder:
    """Map active input features to fixed random output buckets."""
    def __init__(
        self,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        n_features: int = 128,
        n_buckets: int = 128,
        mapping: ArrayLike | None = None,
    ) -> None:
        _validate_dimensions(n_features, 1)
        _validate_dimensions(n_buckets, 1)
        self.n_features = n_features
        self.n_buckets = n_buckets
        if mapping is None:
            generator = _make_rng(seed, rng)
            values = generator.integers(0, n_buckets, size=n_features, dtype=np.int64)
        else:
            if seed is not None or rng is not None:
                raise ValueError("provide mapping or a random source, not both")
            values = np.asarray(mapping)
            if values.shape != (n_features,) or not np.issubdtype(values.dtype, np.integer):
                raise ValueError("mapping must be an integer vector of shape (n_features,)")
            if np.any(values < 0) or np.any(values >= n_buckets):
                raise ValueError("mapping entries must be valid output bucket indices")
        self.mapping = _readonly_copy(values)

    def transform(self, pattern: ArrayLike) -> BinaryPattern:
        value = _validate_input(pattern, self.n_features)
        output = np.zeros(self.n_buckets, dtype=np.bool_)
        output[self.mapping[value]] = True
        return output

    def transform_batch(self, patterns: ArrayLike) -> BinaryPattern:
        values = _validate_batch(patterns, self.n_features)
        bucket_matrix = np.zeros((self.n_features, self.n_buckets), dtype=np.int8)
        bucket_matrix[np.arange(self.n_features), self.mapping] = 1
        return np.asarray(values.astype(np.int8) @ bucket_matrix > 0, dtype=np.bool_)


@dataclass(frozen=True, slots=True)
class MM01EncoderSet:
    """Four encoders sharing one fixed projection matrix per seed block."""
    identity: IdentityEncoder
    gaussian_threshold: GaussianThresholdEncoder
    kwta: KWTAEncoder
    random_hash: RandomHashEncoder


def build_mm01_encoders(
    *,
    seed: int,
    n_features: int = 128,
    n_active: int = 16,
    k: int = 16,
) -> MM01EncoderSet:
    """Build a reproducible encoder set with shared Gaussian weights.

    A single local RNG samples the projection matrix and hash mapping in a
    deterministic order. The same projection matrix is supplied to E1 and E2.
    """
    _validate_dimensions(n_features, n_active)
    _validate_dimensions(n_features, k)
    generator = _make_rng(seed, None)
    weights = generator.normal(
        loc=0.0,
        scale=1.0 / np.sqrt(n_features),
        size=(n_features, n_features),
    )
    mapping = generator.integers(0, n_features, size=n_features, dtype=np.int64)
    return MM01EncoderSet(
        identity=IdentityEncoder(n_features=n_features),
        gaussian_threshold=GaussianThresholdEncoder(
            n_features=n_features, n_active=n_active, weights=weights
        ),
        kwta=KWTAEncoder(
            n_features=n_features, n_active=n_active, k=k, weights=weights
        ),
        random_hash=RandomHashEncoder(
            n_features=n_features, n_buckets=n_features, mapping=mapping
        ),
    )
