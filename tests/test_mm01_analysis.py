import csv

import pytest

from memory_machine.experiments.mm01 import run_mm01_experiment
from memory_machine.experiments.mm01_analysis import (
    analyze_mm01_by_realized_overlap,
    write_mm01_overlap_analysis,
    write_mm01_overlap_plot,
)


def make_row(block, shared, distance, *, encoder="identity", jaccard=0.5):
    return {
        "block": block,
        "encoder": encoder,
        "shared_active": shared,
        "realized_input_overlap": shared / 16,
        "normalized_hamming_distance": distance,
        "jaccard_similarity": jaccard,
        "reference_output_active": 16,
        "comparison_output_active": 16,
    }


def test_analysis_groups_by_realized_overlap_and_seed_block():
    rows = [
        make_row(0, 4, 0.2),
        make_row(0, 4, 0.4),
        make_row(1, 4, 0.6),
        make_row(0, 8, 0.8),
        make_row(1, 8, 1.0),
    ]
    result = analyze_mm01_by_realized_overlap(rows, bootstrap_samples=500, seed=7)

    block_curve = result["block_curve"]
    at_four = [row for row in block_curve if row["shared_active"] == 4]
    assert len(at_four) == 2
    assert [row["n_pairs"] for row in at_four] == [2, 1]
    assert [row["mean_normalized_hamming_distance"] for row in at_four] == pytest.approx([0.3, 0.6])

    across = result["across_block_curve"]
    four = next(row for row in across if row["shared_active"] == 4)
    assert four["n_blocks"] == 2
    # Blocks receive equal weight: (0.3 + 0.6) / 2, not a pair-weighted mean.
    assert four["mean_normalized_hamming_distance"] == pytest.approx(0.45)
    assert four["sd_between_blocks_normalized_hamming_distance"] == pytest.approx(0.3 / (2 ** 0.5))
    assert four["ci95_lower_normalized_hamming_distance"] <= 0.45
    assert four["ci95_upper_normalized_hamming_distance"] >= 0.45
    assert "seed-block means" in four["interval_method"]


def test_analysis_is_deterministic_for_fixed_bootstrap_seed():
    rows = [make_row(block, 8, 0.2 + block * 0.1) for block in range(5)]
    first = analyze_mm01_by_realized_overlap(rows, bootstrap_samples=500, seed=123)
    second = analyze_mm01_by_realized_overlap(rows, bootstrap_samples=500, seed=123)
    assert first == second


def test_single_block_reports_degenerate_interval_and_block_count():
    result = analyze_mm01_by_realized_overlap(
        [make_row(0, 2, 0.25)], bootstrap_samples=100
    )
    row = result["across_block_curve"][0]
    assert row["n_blocks"] == 1
    assert row["interval_status"] == "insufficient blocks; degenerate interval"
    assert row["ci95_lower_normalized_hamming_distance"] == 0.25
    assert row["ci95_upper_normalized_hamming_distance"] == 0.25


@pytest.mark.parametrize(
    "bad_row",
    [
        {**make_row(0, 4, 0.2), "realized_input_overlap": 0.5},
        {**make_row(0, 4, 0.2), "normalized_hamming_distance": 1.2},
        {**make_row(0, 4, 0.2), "shared_active": 17},
    ],
)
def test_analysis_rejects_inconsistent_or_invalid_rows(bad_row):
    with pytest.raises(ValueError):
        analyze_mm01_by_realized_overlap([bad_row], bootstrap_samples=100)


def test_analysis_rejects_missing_columns_and_bad_bootstrap_count():
    with pytest.raises(ValueError, match="missing required fields"):
        analyze_mm01_by_realized_overlap([{"block": 0}], bootstrap_samples=100)
    with pytest.raises(ValueError):
        analyze_mm01_by_realized_overlap([make_row(0, 4, 0.2)], bootstrap_samples=99)


def test_analysis_writes_separate_block_and_across_block_csvs(tmp_path):
    rows = [make_row(0, 4, 0.2), make_row(1, 4, 0.4)]
    analysis = analyze_mm01_by_realized_overlap(rows, bootstrap_samples=100)
    block_path, across_path = write_mm01_overlap_analysis(analysis, tmp_path)

    with block_path.open(encoding="utf-8") as handle:
        block_rows = list(csv.DictReader(handle))
    with across_path.open(encoding="utf-8") as handle:
        across_rows = list(csv.DictReader(handle))
    assert len(block_rows) == 2
    assert len(across_rows) == 1
    assert across_rows[0]["n_blocks"] == "2"



def test_analysis_plot_is_written_with_axes_legend_and_interval_labels(tmp_path):
    rows = [
        make_row(0, 4, 0.25, encoder="identity"),
        make_row(1, 4, 0.35, encoder="identity"),
        make_row(0, 8, 0.55, encoder="identity"),
        make_row(1, 8, 0.65, encoder="identity"),
    ]
    analysis = analyze_mm01_by_realized_overlap(rows, bootstrap_samples=200, seed=4)
    path = write_mm01_overlap_plot(analysis, tmp_path / "curve.svg")
    svg = path.read_text(encoding="utf-8")
    assert svg.startswith('<svg xmlns="http://www.w3.org/2000/svg"')
    assert "Realized input overlap" in svg
    assert "Mean normalized output Hamming distance" in svg
    assert "identity" in svg
    assert "95% block-bootstrap CI" in svg


def test_analysis_plot_rejects_missing_curve_data(tmp_path):
    with pytest.raises(ValueError):
        write_mm01_overlap_plot({"across_block_curve": []}, tmp_path / "empty.svg")



def test_analysis_accepts_actual_mm01_runner_output():
    run = run_mm01_experiment(
        n_blocks=2,
        pairs_per_condition=5,
        retention_probabilities=(0.0, 0.5, 1.0),
        base_seed=20261130,
    )
    analysis = analyze_mm01_by_realized_overlap(
        run["pair_results"], bootstrap_samples=200, seed=9
    )
    assert {row["encoder"] for row in analysis["across_block_curve"]} == {
        "identity", "gaussian_threshold", "kwta", "random_hash"
    }
    assert all(0.0 <= row["mean_normalized_hamming_distance"] <= 1.0
               for row in analysis["across_block_curve"])
