import numpy as np

from memory_machine.experiments.mm03 import run_mm03_experiment


def test_mm03_pairs_cues_across_encoders_loads_and_thresholds():
    result = run_mm03_experiment(
        n_blocks=2,
        base_seed=44,
        bank_sizes=(2, 4),
        omissions=(0, 1),
        intrusions=(0, 1),
        n_features=12,
        n_active=3,
        n_targets=2,
        distractor_overlap_levels=(2,),
        threshold_fractions=(0.5, 1.0),
    )
    assert len(result["trials"]) == 2 * 2 * 2 * 2 * 2 * 4 * 2
    assert len(result["network"]) == 2 * 4 * 2
    assert len(result["bank_design"]) == 2 * 2
    groups = {}
    for row in result["trials"]:
        key = (
            row["seed_block"], row["target_index"],
            row["omissions"], row["intrusions"],
        )
        groups.setdefault(key, set()).add(
            (row["removed_indices"], row["inserted_indices"])
        )
    assert all(len(values) == 1 for values in groups.values())


def test_mm03_clean_identity_cue_is_exact_at_willshaw_threshold():
    result = run_mm03_experiment(
        n_blocks=1,
        base_seed=45,
        bank_sizes=(2,),
        omissions=(0,),
        intrusions=(0,),
        n_features=12,
        n_active=3,
        n_targets=2,
        distractor_overlap_levels=(2,),
        threshold_fractions=(1.0,),
    )
    rows = [
        row for row in result["trials"]
        if row["encoder"] == "identity"
    ]
    assert len(rows) == 2
    assert all(row["exact_reconstruction"] == 1 for row in rows)
    assert all(row["baseline_unique_correct"] == 1 for row in rows)


def test_mm03_baseline_is_constant_across_associative_thresholds():
    result = run_mm03_experiment(
        n_blocks=1,
        base_seed=46,
        bank_sizes=(2, 4),
        omissions=(0, 1),
        intrusions=(0,),
        n_features=12,
        n_active=3,
        n_targets=2,
        distractor_overlap_levels=(2,),
        threshold_fractions=(0.5, 0.75, 1.0),
    )
    groups = {}
    for row in result["trials"]:
        key = (
            row["seed_block"], row["target_index"], row["encoder"],
            row["bank_size"], row["omissions"], row["intrusions"],
        )
        groups.setdefault(key, set()).add(
            (row["baseline_unique_correct"], row["baseline_tie_aware_target_hit"])
        )
    assert all(len(values) == 1 for values in groups.values())
