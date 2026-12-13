import numpy as np
import pytest

from memory_machine.experiments.mm02 import (
    make_exact_corrupted_cue,
    run_mm02_experiment,
)


def test_exact_corruption_counts_and_cardinality():
    target = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=np.bool_)
    cue, removed, inserted = make_exact_corrupted_cue(
        target, omissions=2, intrusions=1, rng=np.random.default_rng(7)
    )
    assert len(removed) == 2
    assert len(inserted) == 1
    assert np.count_nonzero(target & ~cue) == 2
    assert np.count_nonzero(~target & cue) == 1
    assert int(cue.sum()) == 2


def test_exact_corruption_reproducible_and_does_not_mutate_target():
    target = np.array([1, 1, 0, 0, 0], dtype=np.bool_)
    original = target.copy()
    a = make_exact_corrupted_cue(
        target, omissions=1, intrusions=2, rng=np.random.default_rng(11)
    )
    b = make_exact_corrupted_cue(
        target, omissions=1, intrusions=2, rng=np.random.default_rng(11)
    )
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1:] == b[1:]
    np.testing.assert_array_equal(target, original)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"omissions": 3, "intrusions": 0}, ValueError),
        ({"omissions": 0, "intrusions": 6}, ValueError),
        ({"omissions": -1, "intrusions": 0}, ValueError),
        ({"omissions": True, "intrusions": 0}, TypeError),
    ],
)
def test_exact_corruption_rejects_invalid_counts(kwargs, error):
    target = np.array([1, 1, 0, 0, 0], dtype=np.bool_)
    with pytest.raises(error):
        make_exact_corrupted_cue(
            target, rng=np.random.default_rng(1), **kwargs
        )


def test_mm02_small_run_has_expected_rows_and_fixed_targets():
    result = run_mm02_experiment(
        n_blocks=2,
        base_seed=123,
        bank_sizes=(2, 4),
        omissions=(0, 1),
        intrusions=(0, 1),
        n_features=12,
        n_active=3,
        n_targets=2,
    )
    # blocks x targets x cue cells x bank sizes x encoders
    assert len(result["trials"]) == 2 * 2 * 2 * 2 * 2 * 4
    assert len(result["collisions"]) == 2 * 4 * 2
    assert len(result["blocks"]) == 2
    assert result["metadata"][0]["expected_trial_count"] == 128
    for block in (0, 1):
        rows = [r for r in result["trials"] if r["seed_block"] == block]
        for target in (0, 1):
            target_rows = [r for r in rows if r["target_index"] == target]
            ids_by_load = {
                load: {r["target_id"] for r in target_rows if r["bank_size"] == load}
                for load in (2, 4)
            }
            assert ids_by_load[2] == ids_by_load[4]
        assert {r["unique_correct"] for r in rows} <= {0, 1}
        assert {r["tie_aware_target_hit"] for r in rows} <= {0, 1}
        assert {r["ambiguous_minimum"] for r in rows} <= {0, 1}


def test_clean_identity_query_is_unique_correct_in_target_only_bank():
    result = run_mm02_experiment(
        n_blocks=1,
        base_seed=9,
        bank_sizes=(2,),
        omissions=(0,),
        intrusions=(0,),
        n_features=12,
        n_active=3,
        n_targets=2,
    )
    identity_rows = [
        r for r in result["trials"]
        if r["encoder"] == "identity"
    ]
    assert len(identity_rows) == 2
    assert all(r["unique_correct"] == 1 for r in identity_rows)
    assert all(r["target_distance"] == 0 for r in identity_rows)
