import numpy as np
import pytest

from memory_machine.associative import WillshawAssociativeMemory


def test_willshaw_stores_cooccurrences_and_recalls_clean_pattern():
    patterns = np.array(
        [
            [1, 1, 0, 0],
            [0, 0, 1, 1],
        ],
        dtype=np.bool_,
    )
    memory = WillshawAssociativeMemory().fit(patterns)
    np.testing.assert_array_equal(
        memory.recall(patterns[0], threshold=2), patterns[0]
    )
    assert memory.n_patterns == 2
    assert memory.n_features == 4


def test_willshaw_weights_are_symmetric_and_diagonal_is_learned():
    patterns = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.bool_)
    weights = WillshawAssociativeMemory().fit(patterns).weights
    np.testing.assert_array_equal(weights, weights.T)
    assert weights[0, 0]
    assert weights[1, 1]
    assert weights[2, 2]
    assert not weights[0, 1]


def test_willshaw_recall_can_complete_missing_features():
    pattern = np.array([1, 1, 1, 0, 0], dtype=np.bool_)
    memory = WillshawAssociativeMemory().fit(pattern[None, :])
    cue = np.array([1, 1, 0, 0, 0], dtype=np.bool_)
    np.testing.assert_array_equal(memory.recall(cue, threshold=2), pattern)


def test_willshaw_requires_fit_and_validates_inputs():
    memory = WillshawAssociativeMemory()
    with pytest.raises(RuntimeError):
        memory.recall(np.array([1, 0], dtype=np.bool_), threshold=1)
    with pytest.raises(TypeError):
        memory.fit(np.array([[1, 0]], dtype=np.int64))
    with pytest.raises(ValueError):
        memory.recall(np.array([1, 0], dtype=np.bool_), threshold=0)
    with pytest.raises(TypeError):
        memory.recall(np.array([1, 0], dtype=np.bool_), threshold=True)
