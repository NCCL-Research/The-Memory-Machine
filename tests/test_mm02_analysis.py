import numpy as np

from memory_machine.experiments.mm02 import run_mm02_experiment
from memory_machine.experiments.mm02_analysis import summarize_mm02_results


def test_mm02_analysis_uses_seed_blocks_and_returns_paired_contrasts():
    result = run_mm02_experiment(
        n_blocks=3,
        base_seed=77,
        bank_sizes=(2, 4),
        omissions=(0, 1),
        intrusions=(0, 1),
        n_features=12,
        n_active=3,
        n_targets=2,
    )
    analysis = summarize_mm02_results(result, bootstrap_seed=5, n_bootstrap=200)
    assert len(analysis["cell_summaries"]) == 4 * 2 * 2 * 2
    assert analysis["block_summaries"]
    assert len(analysis["overall_summaries"]) == 4 * 2
    assert len(analysis["overall_block_summaries"]) == 4 * 2 * 3 * 6
    assert analysis["contrasts"]
    assert all(row["n_seed_blocks"] == 3 for row in analysis["cell_summaries"])
    assert all(row["n_seed_blocks"] == 3 for row in analysis["contrasts"])
    identity_clean = next(
        row for row in analysis["cell_summaries"]
        if row["encoder"] == "identity"
        and row["bank_size"] == 2
        and row["omissions"] == 0
        and row["intrusions"] == 0
    )
    assert identity_clean["unique_correct_mean"] == 1.0


def test_mm02_analysis_marks_no_distractor_margin_as_missing():
    result = run_mm02_experiment(
        n_blocks=2,
        base_seed=78,
        bank_sizes=(1,),
        omissions=(0,),
        intrusions=(0,),
        n_features=12,
        n_active=3,
        n_targets=1,
    )
    analysis = summarize_mm02_results(result, n_bootstrap=100)
    row = analysis["cell_summaries"][0]
    assert row["nearest_distractor_margin_mean"] is None
    assert row["nearest_distractor_margin_ci_low"] is None
