import numpy as np
import pytest

from memory_machine.experiments.mm02b import run_mm02b_experiment
from memory_machine.experiments.mm02_analysis import summarize_mm02_results


def test_mm02b_builds_balanced_nested_controlled_distractors():
    result = run_mm02b_experiment(
        n_blocks=2,
        base_seed=91,
        bank_sizes=(2, 4),
        omissions=(0,),
        intrusions=(0,),
        n_features=12,
        n_active=3,
        n_targets=2,
        distractor_overlap_levels=(2,),
    )
    assert len(result["trials"]) == 2 * 2 * 1 * 1 * 2 * 4
    assert len(result["bank_design"]) == 2 * 2
    for block in (0, 1):
        rows = [r for r in result["bank_design"] if r["seed_block"] == block]
        assert {r["distractor_target_overlap"] for r in rows} == {2}
        assert {r["distractor_slot"] for r in rows} == {0}
        assert {r["target_index"] for r in rows} == {0, 1}
        trial_rows = [r for r in result["trials"] if r["seed_block"] == block]
        for target in (0, 1):
            target_rows = [r for r in trial_rows if r["target_index"] == target]
            assert {r["target_id"] for r in target_rows} == {
                f"b{block:03d}_t{target:03d}"
            }
            assert {r["unique_correct"] for r in target_rows
                    if r["encoder"] == "identity"} == {1}


def test_mm02b_is_reproducible_and_analysis_compatible():
    kwargs = dict(
        n_blocks=2,
        base_seed=92,
        bank_sizes=(2, 4),
        omissions=(0, 1),
        intrusions=(0, 1),
        n_features=12,
        n_active=3,
        n_targets=2,
        distractor_overlap_levels=(2,),
    )
    first = run_mm02b_experiment(**kwargs)
    second = run_mm02b_experiment(**kwargs)
    assert first["blocks"] == second["blocks"]
    assert first["bank_design"] == second["bank_design"]
    assert first["trials"] == second["trials"]
    analysis = summarize_mm02_results(first, n_bootstrap=100)
    assert analysis["cell_summaries"]
    assert analysis["contrasts"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bank_sizes": (2, 5)},
        {"distractor_overlap_levels": (3,)},
    ],
)
def test_mm02b_rejects_invalid_controlled_bank_design(kwargs):
    base = dict(
        n_blocks=1,
        bank_sizes=(2, 4),
        omissions=(0,),
        intrusions=(0,),
        n_features=12,
        n_active=3,
        n_targets=2,
        distractor_overlap_levels=(2,),
    )
    base.update(kwargs)
    with pytest.raises(ValueError):
        run_mm02b_experiment(**base)


def test_mm02b_overlap_tiers_are_balanced_across_nested_loads():
    from collections import Counter
    from memory_machine.experiments.mm02b import _make_controlled_bank

    _, design = _make_controlled_bank(
        np.random.default_rng(101),
        n_features=128,
        n_active=16,
        n_targets=8,
        n_distractors_per_target=15,
        overlap_levels=(14, 12, 8),
    )
    expected = {
        1: Counter({14: 3, 12: 3, 8: 2}),
        3: Counter({14: 8, 12: 8, 8: 8}),
        7: Counter({14: 19, 12: 19, 8: 18}),
        15: Counter({14: 40, 12: 40, 8: 40}),
    }
    for slots_per_target, counts in expected.items():
        observed = Counter(
            row["distractor_target_overlap"]
            for row in design
            if row["distractor_slot"] < slots_per_target
        )
        assert observed == counts
