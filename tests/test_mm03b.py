from memory_machine.experiments.mm03_analysis import summarize_mm03_results
from memory_machine.experiments.mm03b import run_mm03b_experiment


def test_mm03b_sparsity_sweep_produces_paired_reconstruction_trials():
    result = run_mm03b_experiment(
        n_blocks=2,
        base_seed=61,
        bank_sizes=(2, 4),
        sparsities=(3, 4),
        corruption_fractions=(0.0, 0.5),
        threshold_fractions=(0.5, 1.0),
        n_features=12,
        n_targets=2,
    )
    assert len(result["trials"]) == 2 * 2 * 2 * 2 * 2 * 2 * 2
    assert len(result["network"]) == 2 * 2 * 2
    assert result["metadata"][0]["expected_trial_count"] == 128
    assert {row["n_active"] for row in result["trials"]} == {3, 4}
    assert all(row["n_seed_blocks"] == 2
               for row in summarize_mm03_results(result, n_bootstrap=100)["cell_summaries"])


def test_mm03b_corruption_counts_scale_with_pattern_sparsity():
    result = run_mm03b_experiment(
        n_blocks=1,
        base_seed=62,
        bank_sizes=(2,),
        sparsities=(4,),
        corruption_fractions=(0.0, 0.25, 0.5, 0.75),
        threshold_fractions=(1.0,),
        n_features=12,
        n_targets=2,
    )
    counts = {
        (row["omission_fraction"], row["intrusion_fraction"]):
        (row["omissions"], row["intrusions"])
        for row in result["trials"]
    }
    assert counts[(0.25, 0.5)] == (1, 2)
    assert counts[(0.75, 0.0)] == (3, 0)
