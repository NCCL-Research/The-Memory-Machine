import numpy as np
import pytest

from memory_machine.encoding import (
    GaussianThresholdEncoder,
    IdentityEncoder,
    KWTAEncoder,
    RandomHashEncoder,
    build_mm01_encoders,
)


def sparse_pattern(n=128, k=16):
    value = np.zeros(n, dtype=np.bool_)
    value[:k] = True
    return value


def test_identity_returns_equal_but_independent_copy():
    pattern = sparse_pattern()
    result = IdentityEncoder().transform(pattern)
    np.testing.assert_array_equal(result, pattern)
    assert result is not pattern
    result[0] = False
    assert pattern[0]


def test_gaussian_encoder_is_reproducible_and_fixed():
    a = GaussianThresholdEncoder(seed=42)
    b = GaussianThresholdEncoder(seed=42)
    pattern = sparse_pattern()
    np.testing.assert_array_equal(a.transform(pattern), b.transform(pattern))
    np.testing.assert_array_equal(a.weights, b.weights)
    assert not a.weights.flags.writeable


def test_kwta_returns_exactly_k_active_outputs():
    encoder = KWTAEncoder(seed=3, k=16)
    result = encoder.transform(sparse_pattern())
    assert result.shape == (128,)
    assert result.dtype == np.bool_
    assert int(result.sum()) == 16


def test_kwta_ties_resolve_to_lower_index():
    weights = np.zeros((4, 4), dtype=np.float64)
    encoder = KWTAEncoder(n_features=4, n_active=1, k=2, weights=weights)
    result = encoder.transform(np.array([True, False, False, False], dtype=np.bool_))
    np.testing.assert_array_equal(result, np.array([True, True, False, False]))


def test_hash_encoder_uses_fixed_mapping_and_is_reproducible():
    a = RandomHashEncoder(seed=17)
    b = RandomHashEncoder(seed=17)
    np.testing.assert_array_equal(a.mapping, b.mapping)
    np.testing.assert_array_equal(a.transform(sparse_pattern()), b.transform(sparse_pattern()))
    assert not a.mapping.flags.writeable


def test_hash_encoder_collapses_features_in_same_bucket():
    encoder = RandomHashEncoder(
        n_features=4, n_buckets=2, seed=1
    )
    mapping = np.array([0, 0, 1, 1])
    mapping.setflags(write=False)
    encoder.mapping = mapping
    pattern = np.array([True, True, False, False], dtype=np.bool_)
    np.testing.assert_array_equal(
        encoder.transform(pattern), np.array([True, False], dtype=np.bool_)
    )


def test_mm01_factory_shares_projection_weights():
    encoders = build_mm01_encoders(seed=2026)
    np.testing.assert_array_equal(
        encoders.gaussian_threshold.weights, encoders.kwta.weights
    )
    assert encoders.gaussian_threshold.weights is not encoders.kwta.weights
    np.testing.assert_array_equal(
        encoders.gaussian_threshold.transform(sparse_pattern()),
        build_mm01_encoders(seed=2026).gaussian_threshold.transform(sparse_pattern()),
    )


def test_mm01_factory_outputs_have_expected_shape_and_dtype():
    encoders = build_mm01_encoders(seed=5)
    pattern = sparse_pattern()
    for encoder in (
        encoders.identity,
        encoders.gaussian_threshold,
        encoders.kwta,
        encoders.random_hash,
    ):
        result = encoder.transform(pattern)
        assert result.shape == (128,)
        assert result.dtype == np.bool_


@pytest.mark.parametrize("bad", [np.zeros((128,), dtype=np.int8), np.zeros((128,), dtype=np.int64)])
def test_encoders_reject_non_boolean_inputs(bad):
    with pytest.raises(TypeError):
        IdentityEncoder().transform(bad)


def test_encoders_reject_wrong_shape():
    with pytest.raises(ValueError):
        IdentityEncoder().transform(np.zeros(127, dtype=np.bool_))


def test_random_encoders_require_exactly_one_random_source():
    with pytest.raises(ValueError):
        GaussianThresholdEncoder()
    with pytest.raises(ValueError):
        RandomHashEncoder(seed=1, rng=np.random.default_rng(1))


def test_kwta_rejects_invalid_k():
    with pytest.raises(ValueError):
        KWTAEncoder(k=0, seed=1)


def test_batch_transforms_match_single_pattern_transforms():
    patterns = np.stack([sparse_pattern(), np.roll(sparse_pattern(), 7)])
    encoders = build_mm01_encoders(seed=91)
    for encoder in (
        encoders.identity,
        encoders.gaussian_threshold,
        encoders.kwta,
        encoders.random_hash,
    ):
        batch = encoder.transform_batch(patterns)
        individual = np.stack([encoder.transform(pattern) for pattern in patterns])
        np.testing.assert_array_equal(batch, individual)


def test_batch_transform_rejects_invalid_shape_and_dtype():
    encoder = IdentityEncoder()
    with pytest.raises(ValueError):
        encoder.transform_batch(np.zeros(128, dtype=np.bool_))
    with pytest.raises(TypeError):
        encoder.transform_batch(np.zeros((2, 128), dtype=np.int8))


def test_kwta_batch_and_single_transforms_share_tie_breaking():
    weights = np.zeros((6, 6), dtype=np.float64)
    encoder = KWTAEncoder(n_features=6, n_active=2, k=3, weights=weights)
    patterns = np.zeros((4, 6), dtype=np.bool_)
    batch = encoder.transform_batch(patterns)
    individual = np.stack([encoder.transform(row) for row in patterns])
    np.testing.assert_array_equal(batch, individual)
    np.testing.assert_array_equal(
        batch,
        np.tile(np.array([True, True, True, False, False, False]), (4, 1)),
    )


def test_all_encoders_accept_empty_batches_with_stable_output_shape():
    encoders = build_mm01_encoders(seed=20261129)
    empty = np.zeros((0, 128), dtype=np.bool_)
    for encoder in (
        encoders.identity,
        encoders.gaussian_threshold,
        encoders.kwta,
        encoders.random_hash,
    ):
        result = encoder.transform_batch(empty)
        assert result.shape == (0, 128)
        assert result.dtype == np.bool_
