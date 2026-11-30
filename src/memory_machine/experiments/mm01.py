"""Reproducible execution and CSV export for exploratory MM-01 runs.

The runner implements the proposed computational comparison only. It does not
measure biological memory, retrieval, or pattern completion.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
from typing import Iterable

import numpy as np

from memory_machine.data.patterns import make_overlapping_pair
from memory_machine.encoding import build_mm01_encoders


DEFAULT_RETENTION_PROBABILITIES = (0.0, 0.2, 0.4, 0.6, 0.8)


def _validate_design(
    n_blocks: int,
    pairs_per_condition: int,
    retention_probabilities: Iterable[float],
    base_seed: int,
) -> tuple[float, ...]:
    for name, value in (("n_blocks", n_blocks), ("pairs_per_condition", pairs_per_condition),
                        ("base_seed", base_seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if n_blocks < 1 or pairs_per_condition < 1:
        raise ValueError("n_blocks and pairs_per_condition must be positive")
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative")
    probabilities = tuple(float(p) for p in retention_probabilities)
    if not probabilities:
        raise ValueError("at least one retention probability is required")
    if any(not np.isfinite(p) or not 0.0 <= p <= 1.0 for p in probabilities):
        raise ValueError("retention probabilities must be finite and in [0, 1]")
    return probabilities


def _collision_diagnostics(
    unique_inputs: np.ndarray,
    encoded_unique: np.ndarray,
) -> dict[str, int | float]:
    """Measure empirical many-to-one collisions over this finite input bank."""
    n_unique_inputs = int(len(unique_inputs))
    _, output_counts = np.unique(encoded_unique, axis=0, return_counts=True)
    n_unique_outputs = int(len(output_counts))
    collided_inputs = int(output_counts[output_counts > 1].sum())
    collision_pairs = int(np.sum(output_counts * (output_counts - 1) // 2))
    possible_pairs = n_unique_inputs * (n_unique_inputs - 1) // 2
    return {
        "unique_input_patterns": n_unique_inputs,
        "unique_output_patterns": n_unique_outputs,
        "collided_unique_inputs": collided_inputs,
        "fraction_unique_inputs_colliding": (
            collided_inputs / n_unique_inputs if n_unique_inputs else 0.0
        ),
        "distinct_input_pair_collision_probability": (
            collision_pairs / possible_pairs if possible_pairs else 0.0
        ),
    }


def _array_sha256(values: np.ndarray) -> str:
    """Hash an array together with its shape and dtype, independent of repr()."""
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(json.dumps({
        "dtype": array.dtype.str,
        "shape": list(array.shape),
    }, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _git_commit() -> tuple[str | None, str]:
    """Return a verified commit identifier, or an explicit unavailable value."""
    supplied = os.environ.get("GITHUB_HEAD_SHA")
    if supplied:
        return supplied, "GITHUB_HEAD_SHA"
    supplied = os.environ.get("GITHUB_SHA")
    if supplied:
        return supplied, "GITHUB_SHA"
    try:
        value = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
        return (value, "git rev-parse") if value else (None, "unavailable")
    except (OSError, subprocess.SubprocessError):
        return None, "unavailable"


def _encoder_parameter_metadata(encoders) -> dict[str, dict]:
    """Describe fixed encoder parameters without embedding large arrays."""
    return {
        "identity": {"n_features": encoders.identity.n_features},
        "gaussian_threshold": {
            "n_features": encoders.gaussian_threshold.n_features,
            "n_active": encoders.gaussian_threshold.n_active,
            "weights_shape": list(encoders.gaussian_threshold.weights.shape),
            "weights_dtype": encoders.gaussian_threshold.weights.dtype.str,
            "weights_sha256": _array_sha256(encoders.gaussian_threshold.weights),
        },
        "kwta": {
            "n_features": encoders.kwta.n_features,
            "n_active": encoders.kwta.n_active,
            "k": encoders.kwta.k,
            "weights_shape": list(encoders.kwta.weights.shape),
            "weights_dtype": encoders.kwta.weights.dtype.str,
            "weights_sha256": _array_sha256(encoders.kwta.weights),
        },
        "random_hash": {
            "n_features": encoders.random_hash.n_features,
            "n_buckets": encoders.random_hash.n_buckets,
            "mapping_shape": list(encoders.random_hash.mapping.shape),
            "mapping_dtype": encoders.random_hash.mapping.dtype.str,
            "mapping_sha256": _array_sha256(encoders.random_hash.mapping),
        },
    }


def _configuration_hash(configuration: dict) -> str:
    canonical = json.dumps(
        configuration, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty result file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_mm01_experiment(
    *,
    n_blocks: int = 30,
    pairs_per_condition: int = 200,
    retention_probabilities: Iterable[float] = DEFAULT_RETENTION_PROBABILITIES,
    base_seed: int = 20261128,
    output_dir: str | Path | None = None,
) -> dict[str, list[dict]]:
    """Run paired MM-01 input/encoder comparisons and optionally save CSVs.

    The seed block is the independent replication unit. Within each block,
    each generated pair is passed to every encoder. Input overlap is measured
    from the generated patterns, not inferred from target retention p.
    """
    probabilities = _validate_design(
        n_blocks, pairs_per_condition, retention_probabilities, base_seed
    )
    seed_sequences = np.random.SeedSequence(base_seed).spawn(n_blocks * 2)
    pair_rows: list[dict] = []
    block_rows: list[dict] = []
    collision_rows: list[dict] = []
    seed_schedule: list[dict[str, int]] = []
    encoder_parameter_sets: list[dict] = []
    encoder_names = ("identity", "gaussian_threshold", "kwta", "random_hash")

    for block_index in range(n_blocks):
        input_seed = int(seed_sequences[2 * block_index].generate_state(1)[0])
        encoder_seed = int(seed_sequences[2 * block_index + 1].generate_state(1)[0])
        input_rng = np.random.default_rng(input_seed)
        encoders = build_mm01_encoders(seed=encoder_seed)
        seed_schedule.append({"block": block_index, "input_seed": input_seed, "encoder_seed": encoder_seed})
        encoder_parameter_sets.append({
            "block": block_index,
            "encoders": _encoder_parameter_metadata(encoders),
        })

        reference_patterns: list[np.ndarray] = []
        comparison_patterns: list[np.ndarray] = []
        pair_conditions: list[tuple[float, int]] = []
        for probability in probabilities:
            for pair_index in range(pairs_per_condition):
                pair = make_overlapping_pair(
                    retention_probability=probability, rng=input_rng
                )
                reference_patterns.append(pair.reference)
                comparison_patterns.append(pair.comparison)
                pair_conditions.append((probability, pair_index))

        references = np.stack(reference_patterns)
        comparisons = np.stack(comparison_patterns)
        all_patterns = np.concatenate((references, comparisons), axis=0)
        unique_inputs = np.unique(all_patterns, axis=0)

        for encoder_name in encoder_names:
            encoder = getattr(encoders, encoder_name)
            encoded_all = encoder.transform_batch(all_patterns)
            encoded_reference = encoded_all[: len(references)]
            encoded_comparison = encoded_all[len(references):]
            distances = np.mean(encoded_reference != encoded_comparison, axis=1)
            intersections = np.count_nonzero(
                encoded_reference & encoded_comparison, axis=1
            )
            unions = np.count_nonzero(
                encoded_reference | encoded_comparison, axis=1
            )
            jaccards = np.divide(
                intersections,
                unions,
                out=np.ones_like(intersections, dtype=np.float64),
                where=unions != 0,
            )
            active_reference = np.count_nonzero(encoded_reference, axis=1)
            active_comparison = np.count_nonzero(encoded_comparison, axis=1)

            encoded_unique = encoder.transform_batch(unique_inputs)
            collision = _collision_diagnostics(unique_inputs, encoded_unique)
            collision_rows.append({
                "block": block_index,
                "encoder": encoder_name,
                **collision,
            })

            for index, (probability, pair_index) in enumerate(pair_conditions):
                realized_shared = int(
                    np.count_nonzero(references[index] & comparisons[index])
                )
                pair_rows.append({
                    "block": block_index,
                    "input_seed": input_seed,
                    "encoder_seed": encoder_seed,
                    "pair_index_within_condition": pair_index,
                    "target_retention_probability": probability,
                    "shared_active": realized_shared,
                    "realized_input_overlap": realized_shared / 16.0,
                    "encoder": encoder_name,
                    "normalized_hamming_distance": float(distances[index]),
                    "jaccard_similarity": float(jaccards[index]),
                    "reference_output_active": int(active_reference[index]),
                    "comparison_output_active": int(active_comparison[index]),
                })

            for probability in probabilities:
                selected = np.array(
                    [condition[0] == probability for condition in pair_conditions],
                    dtype=np.bool_,
                )
                block_rows.append({
                    "block": block_index,
                    "input_seed": input_seed,
                    "encoder_seed": encoder_seed,
                    "target_retention_probability": probability,
                    "encoder": encoder_name,
                    "n_pairs": int(np.count_nonzero(selected)),
                    "mean_realized_input_overlap": float(np.mean([
                        row["realized_input_overlap"]
                        for row in pair_rows[-len(pair_conditions):]
                        if row["encoder"] == encoder_name
                        and row["target_retention_probability"] == probability
                    ])),
                    "mean_normalized_hamming_distance": float(np.mean(distances[selected])),
                    "sd_normalized_hamming_distance": float(np.std(distances[selected], ddof=1))
                    if np.count_nonzero(selected) > 1 else 0.0,
                    "mean_jaccard_similarity": float(np.mean(jaccards[selected])),
                    "mean_reference_output_active": float(np.mean(active_reference[selected])),
                    "mean_comparison_output_active": float(np.mean(active_comparison[selected])),
                })

    result = {
        "pair_results": pair_rows,
        "block_summaries": block_rows,
        "collision_diagnostics": collision_rows,
    }
    if output_dir is not None:
        destination = Path(output_dir)
        _write_csv(destination / "mm01_pair_results.csv", pair_rows)
        _write_csv(destination / "mm01_block_summaries.csv", block_rows)
        _write_csv(destination / "mm01_collision_diagnostics.csv", collision_rows)
        configuration = {
            "study": "MM-01",
            "n_blocks": n_blocks,
            "pairs_per_condition": pairs_per_condition,
            "retention_probabilities": list(probabilities),
            "base_seed": base_seed,
            "input_dimension": 128,
            "input_active_features": 16,
            "encoder_names": list(encoder_names),
            "replication_unit": "seed block",
            "design_version": 1,
        }
        commit, commit_source = _git_commit()
        try:
            package_version = importlib.metadata.version("memory-machine")
        except importlib.metadata.PackageNotFoundError:
            package_version = None
        metadata = {
            "schema_version": 2,
            "study": "MM-01",
            "status": "exploratory computational run",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": configuration,
            "configuration_sha256": _configuration_hash(configuration),
            "git_commit": commit,
            "git_commit_source": commit_source,
            "software": {
                "python_version": platform.python_version(),
                "python_implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "numpy_version": np.__version__,
                "memory_machine_version": package_version,
            },
            "seed_schedule": seed_schedule,
            "encoder_parameters": encoder_parameter_sets,
            "replication_unit": "seed block",
            "interpretation_boundary": (
                "No biological validation, memory retrieval, or pattern-completion "
                "claim is supported by MM-01."
            ),
        }
        (destination / "mm01_run_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    return result
