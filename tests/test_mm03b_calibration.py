from memory_machine.experiments.mm03b import run_mm03b_experiment
from memory_machine.experiments.mm03b_calibration import calibrate_mm03b_thresholds


def test_mm03b_threshold_calibration_uses_disjoint_seed_blocks():
    result = run_mm03b_experiment(
        n_blocks=3,
        base_seed=71,
        bank_sizes=(2, 4),
        sparsities=(3, 4),
        corruption_fractions=(0.0, 0.5),
        threshold_fractions=(0.5, 1.0),
        n_features=12,
        n_targets=2,
    )
    calibrated = calibrate_mm03b_thresholds(
        result, test_blocks=(0,), n_bootstrap=100
    )
    assert len(calibrated["calibration_summary"]) == 4
    assert len(calibrated["holdout_summary"]) == 4
    assert calibrated["split"][0]["n_calibration_blocks"] == 2
    assert calibrated["split"][0]["n_test_blocks"] == 1
    assert all(row["n_test_blocks"] == 1 for row in calibrated["holdout_summary"])
    assert all(row["selected_threshold_fraction"] in (0.5, 1.0)
               for row in calibrated["holdout_summary"])
