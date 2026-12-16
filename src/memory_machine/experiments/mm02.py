"""Paired MM-02 retrieval-selection robustness experiment.

This is a synthetic nearest-neighbour benchmark, not a biological memory model.
The eight probe targets are fixed across nested memory banks; increasing load
adds distractors only. Cue corruption uses exact omission/insertion counts.
"""
from __future__ import annotations

import csv
import hashlib
import json
from math import comb
from pathlib import Path
from typing import Iterable

import numpy as np

from memory_machine.encoding import build_mm01_encoders

DEFAULT_BANK_SIZES = (8, 16, 32, 64, 128)
DEFAULT_OMISSIONS = (0, 2, 4, 6)
DEFAULT_INTRUSIONS = (0, 2, 4, 6)
ENCODER_NAMES = ("identity", "gaussian_threshold", "kwta", "random_hash")


def make_exact_corrupted_cue(
    target: np.ndarray,
    *,
    omissions: int,
    intrusions: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    """Remove exactly d active target bits and add exactly i original zeros."""
    values = np.asarray(target)
    if values.ndim != 1 or values.dtype != np.bool_ or values.size == 0:
        raise ValueError("target must be a non-empty one-dimensional bool array")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    for name, count in (("omissions", omissions), ("intrusions", intrusions)):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        if count < 0:
            raise ValueError(f"{name} must be non-negative")
    active = np.flatnonzero(values)
    inactive = np.flatnonzero(~values)
    if omissions > active.size:
        raise ValueError("omissions cannot exceed target active count")
    if intrusions > inactive.size:
        raise ValueError("intrusions cannot exceed target inactive count")
    removed = np.sort(rng.choice(active, size=omissions, replace=False))
    inserted = np.sort(rng.choice(inactive, size=intrusions, replace=False))
    cue = values.copy()
    cue[removed] = False
    cue[inserted] = True
    return cue, tuple(map(int, removed)), tuple(map(int, inserted))


def _make_unique_patterns(
    rng: np.random.Generator, *, n_patterns: int, n_features: int, n_active: int
) -> np.ndarray:
    """Generate distinct fixed-sparsity binary patterns in seeded order."""
    found: list[np.ndarray] = []
    seen: set[bytes] = set()
    while len(found) < n_patterns:
        row = np.zeros(n_features, dtype=np.bool_)
        row[rng.choice(n_features, size=n_active, replace=False)] = True
        key = row.tobytes()
        if key not in seen:
            seen.add(key)
            found.append(row)
    return np.stack(found)


def _validate_design(
    n_blocks: int,
    base_seed: int,
    bank_sizes: Iterable[int],
    omissions: Iterable[int],
    intrusions: Iterable[int],
    n_features: int,
    n_active: int,
    n_targets: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    for name, value in (("n_blocks", n_blocks), ("base_seed", base_seed),
                        ("n_features", n_features), ("n_active", n_active),
                        ("n_targets", n_targets)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
    if n_blocks < 1 or base_seed < 0:
        raise ValueError("n_blocks must be positive and base_seed non-negative")
    if n_features < 2 or not 1 <= n_active < n_features:
        raise ValueError("require n_features >= 2 and 1 <= n_active < n_features")
    if n_targets < 1:
        raise ValueError("n_targets must be positive")
    sizes = tuple(int(x) for x in bank_sizes)
    ds = tuple(int(x) for x in omissions)
    ins = tuple(int(x) for x in intrusions)
    if not sizes or tuple(sorted(set(sizes))) != sizes:
        raise ValueError("bank_sizes must be non-empty, unique, and increasing")
    if sizes[0] < n_targets or sizes[-1] > 128:
        raise ValueError("bank sizes must be >= n_targets and <= 128")
    if not ds or not ins or any(x < 0 for x in ds + ins):
        raise ValueError("omission and intrusion levels must be non-empty and non-negative")
    if max(ds) > n_active or max(ins) > n_features - n_active:
        raise ValueError("cue corruption exceeds available active/inactive features")
    if sizes[-1] > comb(n_features, n_active):
        raise ValueError("largest bank exceeds the number of distinct fixed-sparsity patterns")
    return sizes, ds, ins


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty result file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_mm02_experiment(
    *,
    n_blocks: int = 30,
    base_seed: int = 20261213,
    bank_sizes: Iterable[int] = DEFAULT_BANK_SIZES,
    omissions: Iterable[int] = DEFAULT_OMISSIONS,
    intrusions: Iterable[int] = DEFAULT_INTRUSIONS,
    n_features: int = 128,
    n_active: int = 16,
    n_targets: int = 8,
    output_dir: str | Path | None = None,
) -> dict[str, list[dict]]:
    """Run MM-02; the independent replication unit is the seed block.

    Per block, one fixed set of targets and one nested bank are shared across
    encoders. Each corrupted cue is generated once and reused across encoders
    and all bank loads. The primary outcome is strict unique-minimum accuracy.
    """
    sizes, ds, ins = _validate_design(
        n_blocks, base_seed, bank_sizes, omissions, intrusions,
        n_features, n_active, n_targets,
    )
    if sizes[-1] > 128:
        raise ValueError("the four MM-01 encoders are configured for at most 128 features")
    seed_sequences = np.random.SeedSequence(base_seed).spawn(n_blocks * 3)
    trial_rows: list[dict] = []
    collision_rows: list[dict] = []
    block_rows: list[dict] = []
    for block in range(n_blocks):
        bank_seed = int(seed_sequences[3 * block].generate_state(1)[0])
        encoder_seed = int(seed_sequences[3 * block + 1].generate_state(1)[0])
        cue_seed = int(seed_sequences[3 * block + 2].generate_state(1)[0])
        bank_rng = np.random.default_rng(bank_seed)
        cue_rng = np.random.default_rng(cue_seed)
        patterns = _make_unique_patterns(
            bank_rng, n_patterns=sizes[-1], n_features=n_features, n_active=n_active
        )
        # Fixed target identities: first n_targets in every nested bank.
        encoders = build_mm01_encoders(
            seed=encoder_seed, n_features=n_features, n_active=n_active, k=n_active
        )
        encoder_map = {
            "identity": encoders.identity,
            "gaussian_threshold": encoders.gaussian_threshold,
            "kwta": encoders.kwta,
            "random_hash": encoders.random_hash,
        }
        encoded_banks = {
            name: encoder.transform_batch(patterns)
            for name, encoder in encoder_map.items()
        }
        block_start = len(trial_rows)
        for name in ENCODER_NAMES:
            encoded = encoded_banks[name]
            for load in sizes:
                bank = encoded[:load]
                unique_count, counts = np.unique(bank, axis=0, return_counts=True)
                collided = int(counts[counts > 1].sum())
                collision_pairs = int(np.sum(counts * (counts - 1) // 2))
                possible_pairs = load * (load - 1) // 2
                collision_rows.append({
                    "seed_block": block, "encoder": name, "bank_size": load,
                    "unique_encoded_patterns": int(len(unique_count)),
                    "collided_stored_patterns": collided,
                    "collision_pairs": collision_pairs,
                    "possible_pairs": possible_pairs,
                    "collision_pair_rate": (
                        collision_pairs / possible_pairs if possible_pairs else 0.0
                    ),
                    "mean_stored_active_count": float(bank.sum(axis=1).mean()),
                })
        # Cue stream advances once per target x (d, i), independent of encoder/load.
        for target_index in range(n_targets):
            target = patterns[target_index]
            for d in ds:
                for i in ins:
                    cue, removed, inserted = make_exact_corrupted_cue(
                        target, omissions=d, intrusions=i, rng=cue_rng
                    )
                    cue_active = int(cue.sum())
                    for name in ENCODER_NAMES:
                        encoded = encoded_banks[name]
                        encoded_cue = encoder_map[name].transform(cue)
                        for load in sizes:
                            bank = encoded[:load]
                            distances = np.count_nonzero(bank != encoded_cue, axis=1)
                            target_distance = int(distances[target_index])
                            distractor_distances = np.delete(distances, target_index)
                            nearest_distractor = (
                                int(distractor_distances.min())
                                if distractor_distances.size else None
                            )
                            minimum = int(distances.min())
                            min_count = int(np.count_nonzero(distances == minimum))
                            target_is_min = target_distance == minimum
                            unique_correct = bool(
                                target_is_min and min_count == 1
                            )
                            margin = (
                                nearest_distractor - target_distance
                                if nearest_distractor is not None else None
                            )
                            trial_rows.append({
                                "seed_block": block,
                                "target_id": f"b{block:03d}_t{target_index:03d}",
                                "target_index": target_index,
                                "encoder": name,
                                "bank_size": load,
                                "omissions": d,
                                "intrusions": i,
                                "total_hamming_corruption": d + i,
                                "removed_indices": ";".join(map(str, removed)),
                                "inserted_indices": ";".join(map(str, inserted)),
                                "cue_active_count": cue_active,
                                "encoded_cue_active_count": int(encoded_cue.sum()),
                                "target_distance": target_distance,
                                "nearest_distractor_distance": nearest_distractor,
                                "nearest_distractor_margin": margin,
                                "unique_correct": int(unique_correct),
                                "tie_aware_target_hit": int(target_is_min),
                                "ambiguous_minimum": int(min_count > 1),
                                "minimum_tie_count": min_count,
                            })
        block_rows.append({
            "seed_block": block,
            "bank_seed": bank_seed,
            "encoder_seed": encoder_seed,
            "cue_seed": cue_seed,
            "n_trials": len(trial_rows) - block_start,
            "n_unique_input_patterns": int(len(np.unique(patterns, axis=0))),
        })
    metadata = {
        "study": "MM-02",
        "claim_boundary": "synthetic nearest-neighbour retrieval selection; not biological memory or reconstruction",
        "n_blocks": n_blocks,
        "base_seed": base_seed,
        "bank_sizes": list(sizes),
        "omissions": list(ds),
        "intrusions": list(ins),
        "n_features": n_features,
        "n_active": n_active,
        "n_targets": n_targets,
        "fixed_target_design": True,
        "seed_streams": ["bank", "encoder", "cue"],
        "independent_replication_unit": "seed_block",
        "expected_trial_count": n_blocks * n_targets * len(ds) * len(ins) * len(sizes) * len(ENCODER_NAMES),
        "configuration_sha256": hashlib.sha256(
            json.dumps({
                "n_blocks": n_blocks, "base_seed": base_seed,
                "bank_sizes": sizes, "omissions": ds, "intrusions": ins,
                "n_features": n_features, "n_active": n_active,
                "n_targets": n_targets,
            }, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    result = {
        "trials": trial_rows,
        "collisions": collision_rows,
        "blocks": block_rows,
        "metadata": [metadata],
    }
    if output_dir is not None:
        directory = Path(output_dir)
        for key in ("trials", "collisions", "blocks", "metadata"):
            _write_rows(directory / f"mm02_{key}.csv", result[key])
    return result
