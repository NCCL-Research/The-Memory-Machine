import numpy as np

from memory_machine.experiments.mm06_visual_features import (
    _cosine_similarity,
    _pearson_similarity,
    _top_k_binary,
)


def test_visual_patch_code_has_exact_sparsity():
    values = np.arange(128, dtype=np.float64)
    code = _top_k_binary(values, k=16)
    assert code.shape == (128,)
    assert code.dtype == np.bool_
    assert int(code.sum()) == 16
    assert np.all(code[-16:])


def test_visual_similarity_metrics_return_one_for_identical_vectors():
    values = np.linspace(0.0, 1.0, 128)
    assert np.isclose(_cosine_similarity(values, values), 1.0)
    assert np.isclose(_pearson_similarity(values, values), 1.0)
