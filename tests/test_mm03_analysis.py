from memory_machine.experiments.mm03 import run_mm03_experiment
from memory_machine.experiments.mm03_analysis import summarize_mm03_results


def test_mm03_analysis_is_seed_block_aware_and_preserves_threshold_factor():
    result = run_mm03_experiment(
        n_blocks=2,
        base_seed=54,
        bank_sizes=(2, 4),
        omissions=(0, 1),
        intrusions=(0, 1),
        n_features=12,
        n_active=3,
        n_targets=2,
        distractor_overlap_levels=(2,),
        threshold_fractions=(0.5, 1.0),
    )
    analysis = summarize_mm03_results(result, n_bootstrap=100)
    assert len(analysis["cell_summaries"]) == 4 * 2 * 2 * 2 * 2
    assert len(analysis["overall_summaries"]) == 4 * 2 * 2
    assert len(analysis["contrasts"]) == len(analysis["cell_summaries"])
    assert all(row["n_seed_blocks"] == 2 for row in analysis["cell_summaries"])
    assert all(row["n_seed_blocks"] == 2 for row in analysis["contrasts"])
    assert all("f1_mean" in row for row in analysis["cell_summaries"])
