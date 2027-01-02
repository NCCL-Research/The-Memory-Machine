"""Tests for MM-07 binary representation generation."""
import numpy as np
import pytest
from memory_machine.experiments.mm07.representations import (
    generate_binary_representations,
    generate_pair_with_overlap,
)


def test_binary_representations_have_requested_shape_and_sparsity():
    patterns = generate_binary_representations(12, 256, 20, seed=17)
    assert patterns.shape == (12, 256)
    assert patterns.dtype == np.uint8
    assert set(np.unique(patterns)).issubset({0, 1})
    np.testing.assert_array_equal(patterns.sum(axis=1), 20)


def test_binary_representations_are_reproducible():
    first = generate_binary_representations(8, 64, 7, seed=123)
    second = generate_binary_representations(8, 64, 7, seed=123)
    np.testing.assert_array_equal(first, second)


def test_different_seeds_change_sampled_patterns():
    first = generate_binary_representations(8, 64, 7, seed=1)
    second = generate_binary_representations(8, 64, 7, seed=2)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("n_shared", [0, 2, 8, 19, 20])
def test_pair_has_exact_requested_overlap(n_shared):
    pair = generate_pair_with_overlap(256, 20, n_shared, seed=42)
    assert pair.shape == (2, 256)
    np.testing.assert_array_equal(pair.sum(axis=1), [20, 20])
    assert np.count_nonzero(pair[0] & pair[1]) == n_shared


def test_pair_generation_is_reproducible():
    first = generate_pair_with_overlap(64, 10, 4, seed=9)
    second = generate_pair_with_overlap(64, 10, 4, seed=9)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("args", [(0, 10, 2), (2, 0, 1), (2, 10, 0), (2, 10, 11)])
def test_invalid_dimensions_are_rejected(args):
    with pytest.raises(ValueError):
        generate_binary_representations(*args)


def test_infeasible_pair_overlap_is_rejected():
    with pytest.raises(ValueError, match="infeasible"):
        generate_pair_with_overlap(10, 8, 2)


def test_boolean_dimensions_are_rejected():
    with pytest.raises(TypeError):
        generate_binary_representations(True, 10, 2)
