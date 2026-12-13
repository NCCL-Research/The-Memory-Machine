"""MM-03: Willshaw-style associative reconstruction benchmark."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from memory_machine.associative import WillshawAssociativeMemory
from memory_machine.encoding import build_mm01_encoders
from memory_machine.experiments.mm02 import (
    DEFAULT_INTRUSIONS,
    DEFAULT_OMISSIONS,
    ENCODER_NAMES,
    _validate_design,
    make_exact_corrupted_cue,
)
from memory_machine.experiments.mm02b import _make_controlled_bank

DEFAULT_THRESHOLD_FRACTIONS = (0.5, 0.75, 1.0, 1.25)
_POPCOUNT = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1
).sum(axis=1).astype(np.uint8)


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty result file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_mm03_experiment(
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
    threshold_fractions: Iterable[float] = DEFAULT_THRESHOLD_FRACTIONS,
    output_dir: str | Path | None = None,
) -> dict[str, list[dict]]:
    """Compare associative reconstruction with nearest-neighbour selection.

    Each stored representation is auto-associated with itself in a binary
    Willshaw matrix. A cue activates output units whose co-occurrence score
    reaches a threshold. Threshold fractions are evaluated as a sweep; no
    threshold is selected using the evaluation targets.
    """
    sizes, ds, ins = _validate_design(
        n_blocks, base_seed, bank_sizes, omissions, intrusions,
        n_features, n_active, n_targets,
    )
    if n_targets < 2:
        raise ValueError("MM-03 requires at least two target patterns")
    if any(size % n_targets for size in sizes):
        raise ValueError("every bank size must be divisible by n_targets")
    slots_by_load = tuple(size // n_targets - 1 for size in sizes)
    if slots_by_load[0] != 0 or tuple(sorted(set(slots_by_load))) != slots_by_load:
        raise ValueError("bank sizes must start with the target-only bank and increase")
    overlap_levels = tuple(int(x) for x in distractor_overlap_levels)
    if not overlap_levels or any(not 1 <= x < n_active for x in overlap_levels):
        raise ValueError("distractor overlap levels must be in [1, n_active - 1]")
    fractions = tuple(float(x) for x in threshold_fractions)
    if not fractions or any(not np.isfinite(x) or x <= 0 for x in fractions):
        raise ValueError("threshold fractions must be finite and positive")
    if tuple(sorted(set(fractions))) != fractions:
        raise ValueError("threshold_fractions must be unique and increasing")

    seed_sequences = np.random.SeedSequence(base_seed).spawn(n_blocks * 3)
    trial_rows: list[dict] = []
    network_rows: list[dict] = []
    block_rows: list[dict] = []
    bank_design_rows: list[dict] = []
    n_distractors = slots_by_load[-1]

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
        bank_design_rows.extend({"seed_block": block, **row} for row in design)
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
        # Generate each raw cue once, then reuse it across every encoder/load.
        cue_records = []
        for target_index in range(n_targets):
            target = patterns[target_index]
            for d in ds:
                for i in ins:
                    cue, removed, inserted = make_exact_corrupted_cue(
                        target, omissions=d, intrusions=i, rng=cue_rng
                    )
                    cue_records.append(
                        (target_index, target, d, i, cue, removed, inserted)
                    )

        for name in ENCODER_NAMES:
            encoder = encoder_map[name]
            encoded_bank = encoded_banks[name]
            for load in sizes:
                bank = encoded_bank[:load]
                packed_bank = np.packbits(bank, axis=1)
                memory = WillshawAssociativeMemory(n_features=n_features).fit(bank)
                weights = memory.weights
                network_rows.append({
                    "seed_block": block,
                    "encoder": name,
                    "bank_size": load,
                    "n_stored_patterns": memory.n_patterns,
                    "synapse_density": float(weights.mean()),
                    "mean_stored_active_count": float(bank.sum(axis=1).mean()),
                })
                for (
                    target_index, target, d, i, cue, removed, inserted
                ) in cue_records:
                    encoded_target = encoded_bank[target_index]
                    encoded_cue = encoder.transform(cue)
                    scores = memory.activation_scores(encoded_cue)
                    cue_active = int(encoded_cue.sum())
                    packed_cue = np.packbits(encoded_cue)
                    baseline_distances = _POPCOUNT[
                        np.bitwise_xor(packed_bank, packed_cue[None, :])
                    ].sum(axis=1, dtype=np.int64)
                    baseline_target_distance = int(baseline_distances[target_index])
                    baseline_minimum = int(baseline_distances.min())
                    baseline_tie_count = int(
                        np.count_nonzero(baseline_distances == baseline_minimum)
                    )
                    baseline_target_is_min = baseline_target_distance == baseline_minimum
                    baseline_distractors = np.delete(
                        baseline_distances, target_index
                    )
                    baseline_nearest_distractor = int(baseline_distractors.min())
                    for fraction in fractions:
                        threshold = max(1, int(np.ceil(fraction * cue_active)))
                        reconstructed = scores >= threshold
                        tp = int(np.count_nonzero(reconstructed & encoded_target))
                        fp = int(np.count_nonzero(reconstructed & ~encoded_target))
                        fn = int(np.count_nonzero(~reconstructed & encoded_target))
                        output_active = int(reconstructed.sum())
                        precision = tp / (tp + fp) if tp + fp else 0.0
                        recall = tp / (tp + fn) if tp + fn else 0.0
                        f1 = (
                            2 * precision * recall / (precision + recall)
                            if precision + recall else 0.0
                        )
                        union = tp + fp + fn
                        jaccard = tp / union if union else 1.0
                        packed_output = np.packbits(reconstructed)
                        distances = _POPCOUNT[
                            np.bitwise_xor(packed_bank, packed_output[None, :])
                        ].sum(axis=1, dtype=np.int64)
                        target_distance = int(distances[target_index])
                        distractor_distances = np.delete(distances, target_index)
                        nearest_distractor = int(distractor_distances.min())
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
                            "threshold_fraction": fraction,
                            "threshold": threshold,
                            "cue_active_count": cue_active,
                            "output_active_count": output_active,
                            "tp": tp,
                            "fp": fp,
                            "fn": fn,
                            "precision": precision,
                            "recall": recall,
                            "f1": f1,
                            "jaccard": jaccard,
                            "normalized_hamming": float(
                                np.count_nonzero(reconstructed != encoded_target)
                                / n_features
                            ),
                            "exact_reconstruction": int(
                                np.array_equal(reconstructed, encoded_target)
                            ),
                            "target_distance": target_distance,
                            "baseline_target_distance": baseline_target_distance,
                            "baseline_unique_correct": int(
                                baseline_target_is_min and baseline_tie_count == 1
                            ),
                            "baseline_tie_aware_target_hit": int(baseline_target_is_min),
                            "baseline_nearest_distractor_margin": (
                                baseline_nearest_distractor - baseline_target_distance
                            ),
                            "nearest_distractor_distance": nearest_distractor,
                            "nearest_distractor_margin": nearest_distractor - target_distance,
                            "unique_correct": int(target_is_min and min_count == 1),
                            "tie_aware_target_hit": int(target_is_min),
                            "ambiguous_minimum": int(min_count > 1),
                            "minimum_tie_count": min_count,
                            "removed_indices": ";".join(map(str, removed)),
                            "inserted_indices": ";".join(map(str, inserted)),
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
        "study": "MM-03",
        "model": "Willshaw-style binary auto-associative network",
        "model_reference": "Willshaw, Buneman, and Longuet-Higgins (1969), Nature 222, 960-962, DOI 10.1038/222960a0",
        "claim_boundary": "computational associative reconstruction benchmark; not a biological hippocampal model",
        "n_blocks": n_blocks,
        "base_seed": base_seed,
        "bank_sizes": list(sizes),
        "omissions": list(ds),
        "intrusions": list(ins),
        "n_features": n_features,
        "n_active": n_active,
        "n_targets": n_targets,
        "distractor_overlap_levels": list(overlap_levels),
        "threshold_fractions": list(fractions),
        "threshold_rule": "ceil(threshold_fraction * encoded_cue_active_count)",
        "independent_replication_unit": "seed_block",
        "expected_trial_count": (
            n_blocks * n_targets * len(ds) * len(ins) * len(sizes)
            * len(ENCODER_NAMES) * len(fractions)
        ),
    }
    result = {
        "trials": trial_rows,
        "network": network_rows,
        "blocks": block_rows,
        "bank_design": bank_design_rows,
        "metadata": [metadata],
    }
    if output_dir is not None:
        directory = Path(output_dir)
        for key, rows in result.items():
            _write_rows(directory / f"mm03_{key}.csv", rows)
    return result
