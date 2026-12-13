"""MM-02B: retrieval under controlled target-similar distractor interference.

Unlike MM-02's random distractor banks, each target receives a balanced,
nested set of distractors with prespecified active-feature overlap.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from memory_machine.encoding import build_mm01_encoders
from memory_machine.experiments.mm02 import (
    DEFAULT_INTRUSIONS,
    DEFAULT_OMISSIONS,
    ENCODER_NAMES,
    _validate_design,
    make_exact_corrupted_cue,
)


def _make_controlled_bank(
    rng: np.random.Generator,
    *,
    n_features: int,
    n_active: int,
    n_targets: int,
    n_distractors_per_target: int,
    overlap_levels: tuple[int, ...],
) -> tuple[np.ndarray, list[dict]]:
    """Create fixed targets and target-specific distractors at exact overlap."""
    if not overlap_levels or any(not 1 <= x < n_active for x in overlap_levels):
        raise ValueError("overlap_levels must be between 1 and n_active - 1")
    max_target_overlap = max(1, n_active // 4)
    max_cross_target_overlap = max(1, n_active // 2)
    targets: list[np.ndarray] = []
    seen: set[bytes] = set()
    attempts = 0
    while len(targets) < n_targets:
        attempts += 1
        if attempts > 200_000:
            raise RuntimeError("could not generate sufficiently distinct target patterns")
        candidate = np.zeros(n_features, dtype=np.bool_)
        candidate[rng.choice(n_features, size=n_active, replace=False)] = True
        key = candidate.tobytes()
        if key in seen:
            continue
        if any(
            int(np.count_nonzero(candidate & other)) > max_target_overlap
            for other in targets
        ):
            continue
        seen.add(key)
        targets.append(candidate)

    distractors: list[list[np.ndarray]] = [[] for _ in range(n_targets)]
    design_rows: list[dict] = []
    for target_index, target in enumerate(targets):
        # Rotate tier order across targets so every nested load has a balanced
        # mixture of similarity levels instead of confounding load with tier.
        schedule = tuple(
            overlap_levels[(slot + target_index) % len(overlap_levels)]
            for slot in range(n_distractors_per_target)
        )
        active = np.flatnonzero(target)
        inactive = np.flatnonzero(~target)
        for slot, overlap in enumerate(schedule):
            for attempt in range(20_000):
                shared = rng.choice(active, size=overlap, replace=False)
                inserted = rng.choice(
                    inactive, size=n_active - overlap, replace=False
                )
                candidate = np.zeros(n_features, dtype=np.bool_)
                candidate[shared] = True
                candidate[inserted] = True
                key = candidate.tobytes()
                if key in seen:
                    continue
                if any(
                    int(np.count_nonzero(candidate & other)) > max_cross_target_overlap
                    for other_index, other in enumerate(targets)
                    if other_index != target_index
                ):
                    continue
                seen.add(key)
                distractors[target_index].append(candidate)
                design_rows.append({
                    "target_index": target_index,
                    "distractor_slot": slot,
                    "distractor_target_overlap": overlap,
                    "distractor_target_overlap_fraction": overlap / n_active,
                    "distractor_id": f"t{target_index:03d}_d{slot:03d}",
                })
                break
            else:
                raise RuntimeError(
                    f"could not generate distractor at overlap {overlap} "
                    f"for target {target_index}"
                )

    # Interleave by slot so every nested bank adds the same distractor count
    # to every target. All targets remain at the front of every nested bank.
    ordered = list(targets)
    for slot in range(n_distractors_per_target):
        for target_index in range(n_targets):
            ordered.append(distractors[target_index][slot])
    return np.stack(ordered), design_rows


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty result file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_mm02b_experiment(
    *,
    n_blocks: int = 30,
    base_seed: int = 20261215,
    bank_sizes: Iterable[int] = (8, 16, 32, 64, 128),
    omissions: Iterable[int] = DEFAULT_OMISSIONS,
    intrusions: Iterable[int] = DEFAULT_INTRUSIONS,
    n_features: int = 128,
    n_active: int = 16,
    n_targets: int = 8,
    distractor_overlap_levels: Iterable[int] = (14, 12, 8),
    output_dir: str | Path | None = None,
) -> dict[str, list[dict]]:
    """Run a paired retrieval experiment with controlled near-target distractors.

    At each bank size, every target has the same number of distractors. The
    default design gives each target 15 distractors: five at each of 14, 12,
    and 8 shared active features. The target probes and cues are paired across
    all encoders and nested bank sizes.
    """
    if n_targets < 2:
        raise ValueError("MM-02B requires at least two target patterns")
    sizes, ds, ins = _validate_design(
        n_blocks, base_seed, bank_sizes, omissions, intrusions,
        n_features, n_active, n_targets,
    )
    if any(size % n_targets for size in sizes):
        raise ValueError("every bank size must be divisible by n_targets")
    slots_by_load = tuple(size // n_targets - 1 for size in sizes)
    if slots_by_load[0] != 0 or tuple(sorted(set(slots_by_load))) != slots_by_load:
        raise ValueError("bank sizes must start with the target-only bank and increase")
    overlap_levels = tuple(int(x) for x in distractor_overlap_levels)
    if not overlap_levels or any(not 1 <= x < n_active for x in overlap_levels):
        raise ValueError("distractor overlap levels must be in [1, n_active - 1]")
    n_distractors = slots_by_load[-1]
    seed_sequences = np.random.SeedSequence(base_seed).spawn(n_blocks * 3)
    trial_rows: list[dict] = []
    collision_rows: list[dict] = []
    block_rows: list[dict] = []
    bank_design_rows: list[dict] = []

    for block in range(n_blocks):
        bank_seed = int(seed_sequences[3 * block].generate_state(1)[0])
        encoder_seed = int(seed_sequences[3 * block + 1].generate_state(1)[0])
        cue_seed = int(seed_sequences[3 * block + 2].generate_state(1)[0])
        bank_rng = np.random.default_rng(bank_seed)
        cue_rng = np.random.default_rng(cue_seed)
        patterns, design = _make_controlled_bank(
            bank_rng,
            n_features=n_features,
            n_active=n_active,
            n_targets=n_targets,
            n_distractors_per_target=n_distractors,
            overlap_levels=overlap_levels,
        )
        for row in design:
            bank_design_rows.append({"seed_block": block, **row})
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
                unique, counts = np.unique(bank, axis=0, return_counts=True)
                collided = int(counts[counts > 1].sum())
                collision_pairs = int(np.sum(counts * (counts - 1) // 2))
                possible_pairs = load * (load - 1) // 2
                collision_rows.append({
                    "seed_block": block,
                    "encoder": name,
                    "bank_size": load,
                    "unique_encoded_patterns": int(len(unique)),
                    "collided_stored_patterns": collided,
                    "collision_pairs": collision_pairs,
                    "possible_pairs": possible_pairs,
                    "collision_pair_rate": (
                        collision_pairs / possible_pairs if possible_pairs else 0.0
                    ),
                    "mean_stored_active_count": float(bank.sum(axis=1).mean()),
                })
        for target_index in range(n_targets):
            target = patterns[target_index]
            for d in ds:
                for i in ins:
                    cue, removed, inserted = make_exact_corrupted_cue(
                        target, omissions=d, intrusions=i, rng=cue_rng
                    )
                    for name in ENCODER_NAMES:
                        encoder = encoder_map[name]
                        encoded = encoded_banks[name]
                        encoded_cue = encoder.transform(cue)
                        for load in sizes:
                            bank = encoded[:load]
                            distances = np.count_nonzero(bank != encoded_cue, axis=1)
                            target_distance = int(distances[target_index])
                            distractors = np.delete(distances, target_index)
                            nearest_distractor = int(distractors.min())
                            minimum = int(distances.min())
                            min_count = int(np.count_nonzero(distances == minimum))
                            target_is_min = target_distance == minimum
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
                                "cue_active_count": int(cue.sum()),
                                "encoded_cue_active_count": int(encoded_cue.sum()),
                                "target_distance": target_distance,
                                "nearest_distractor_distance": nearest_distractor,
                                "nearest_distractor_margin": nearest_distractor - target_distance,
                                "unique_correct": int(target_is_min and min_count == 1),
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
        "study": "MM-02B",
        "claim_boundary": "synthetic nearest-neighbour retrieval under controlled interference; not biological memory or reconstruction",
        "n_blocks": n_blocks,
        "base_seed": base_seed,
        "bank_sizes": list(sizes),
        "omissions": list(ds),
        "intrusions": list(ins),
        "n_features": n_features,
        "n_active": n_active,
        "n_targets": n_targets,
        "distractor_overlap_levels": list(overlap_levels),
        "distractors_per_target": n_distractors,
        "fixed_target_design": True,
        "balanced_nested_distractors": True,
        "overlap_tiers_rotated_across_targets": True,
        "independent_replication_unit": "seed_block",
        "expected_trial_count": (
            n_blocks * n_targets * len(ds) * len(ins) * len(sizes) * len(ENCODER_NAMES)
        ),
    }
    result = {
        "trials": trial_rows,
        "collisions": collision_rows,
        "blocks": block_rows,
        "bank_design": bank_design_rows,
        "metadata": [metadata],
    }
    if output_dir is not None:
        directory = Path(output_dir)
        for key, rows in result.items():
            _write_rows(directory / f"mm02b_{key}.csv", rows)
    return result
