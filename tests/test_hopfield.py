import numpy as np
import pytest
from memory_machine.retrieval.hopfield import HopfieldNetwork

def test_single_memory_recalled_from_missing_feature_cue():
    target = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.bool_)
    net = HopfieldNetwork(max_sweeps=20).fit(target[None, :])
    cue = target.copy(); cue[[1, 5]] = False
    observed = np.ones(target.size, dtype=np.bool_); observed[[1, 5]] = False
    result = net.retrieve(cue, clamp_mask=observed, seed=4)
    np.testing.assert_array_equal(result.pattern, target)
    assert result.converged
    assert result.energy_history[-1] <= result.energy_history[0]

def test_weights_symmetric_and_diagonal_zero():
    memories = np.array([[1,0,1,0],[0,1,0,1]], dtype=np.bool_)
    w = HopfieldNetwork().fit(memories).weights
    np.testing.assert_allclose(w, w.T); np.testing.assert_allclose(np.diag(w), 0)

def test_duplicate_and_non_boolean_memories_rejected():
    with pytest.raises(ValueError, match="unique"):
        HopfieldNetwork().fit(np.array([[1,0,1],[1,0,1]], dtype=np.bool_))
    with pytest.raises(TypeError, match="boolean"):
        HopfieldNetwork().fit(np.array([[1,0,1]], dtype=np.int8))

def test_clamp_mask_dimension_checked():
    target = np.array([1,0,1,0], dtype=np.bool_); net = HopfieldNetwork().fit(target[None,:])
    with pytest.raises(ValueError, match="match cue dimension"):
        net.retrieve(target, clamp_mask=np.array([True, False]))

def test_untrained_network_rejected():
    with pytest.raises(RuntimeError, match="not been trained"):
        HopfieldNetwork().retrieve(np.array([1,0], dtype=np.bool_))
