import csv
import hashlib
import json
from datetime import datetime

from memory_machine.experiments.mm01 import run_mm01_experiment


def test_small_mm01_run_is_paired_and_has_expected_rows(tmp_path):
    result = run_mm01_experiment(
        n_blocks=1,
        pairs_per_condition=3,
        retention_probabilities=(0.0, 1.0),
        base_seed=123,
        output_dir=tmp_path,
    )
    assert len(result["pair_results"]) == 2 * 3 * 4
    assert len(result["block_summaries"]) == 2 * 4
    assert len(result["collision_diagnostics"]) == 4

    for row in result["pair_results"]:
        assert row["normalized_hamming_distance"] >= 0.0
        assert row["normalized_hamming_distance"] <= 1.0
        assert row["jaccard_similarity"] >= 0.0
        assert row["jaccard_similarity"] <= 1.0

    for encoder in ("identity", "gaussian_threshold", "kwta", "random_hash"):
        zero = [
            row for row in result["pair_results"]
            if row["encoder"] == encoder
            and row["target_retention_probability"] == 0.0
        ]
        full = [
            row for row in result["pair_results"]
            if row["encoder"] == encoder
            and row["target_retention_probability"] == 1.0
        ]
        assert all(row["realized_input_overlap"] == 0.0 for row in zero)
        assert all(row["realized_input_overlap"] == 1.0 for row in full)
        assert all(row["normalized_hamming_distance"] == 0.0 for row in full)

    with (tmp_path / "mm01_pair_results.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 24
    metadata = json.loads(
        (tmp_path / "mm01_run_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["status"] == "exploratory computational run"
    assert metadata["replication_unit"] == "seed block"


def test_mm01_runs_reproduce_with_same_seed():
    kwargs = {
        "n_blocks": 2,
        "pairs_per_condition": 2,
        "retention_probabilities": (0.2, 0.8),
        "base_seed": 987,
    }
    first = run_mm01_experiment(**kwargs)
    second = run_mm01_experiment(**kwargs)
    assert first == second



def test_mm01_metadata_is_complete_and_hashes_are_verifiable(tmp_path):
    run_mm01_experiment(
        n_blocks=2,
        pairs_per_condition=1,
        retention_probabilities=(0.0, 0.5),
        base_seed=321,
        output_dir=tmp_path,
    )
    metadata = json.loads(
        (tmp_path / "mm01_run_metadata.json").read_text(encoding="utf-8")
    )

    assert metadata["schema_version"] == 2
    assert metadata["status"] == "exploratory computational run"
    assert datetime.fromisoformat(metadata["created_at_utc"]).tzinfo is not None

    canonical = json.dumps(
        metadata["configuration"],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    assert metadata["configuration_sha256"] == hashlib.sha256(canonical).hexdigest()

    assert len(metadata["seed_schedule"]) == 2
    assert [entry["block"] for entry in metadata["seed_schedule"]] == [0, 1]
    assert all(
        set(entry) == {"block", "input_seed", "encoder_seed"}
        for entry in metadata["seed_schedule"]
    )

    parameter_blocks = metadata["encoder_parameters"]
    assert len(parameter_blocks) == 2
    assert [entry["block"] for entry in parameter_blocks] == [0, 1]
    for entry in parameter_blocks:
        parameters = entry["encoders"]
        assert set(parameters) == {
            "identity", "gaussian_threshold", "kwta", "random_hash"
        }
        gaussian_hash = parameters["gaussian_threshold"]["weights_sha256"]
        assert len(gaussian_hash) == 64
        assert gaussian_hash == parameters["kwta"]["weights_sha256"]
        assert len(parameters["random_hash"]["mapping_sha256"]) == 64
    assert metadata["git_commit_source"] in {
        "GITHUB_HEAD_SHA", "GITHUB_SHA", "git rev-parse", "unavailable"
    }
    assert "numpy_version" in metadata["software"]
    assert "python_version" in metadata["software"]
