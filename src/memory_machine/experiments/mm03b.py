"""MM-03B: Willshaw memory coding-sparsity and load calibration."""
from __future__ import annotations

import csv
from math import comb
from pathlib import Path
from typing import Iterable

import numpy as np

from memory_machine.associative import WillshawAssociativeMemory
from memory_machine.experiments.mm02 import _make_unique_patterns, make_exact_corrupted_cue
from memory_machine.experiments.mm03 import _POPCOUNT

DEFAULT_SPARSITIES = (4, 6, 8, 12, 16, 24, 32)
DEFAULT_CORRUPTION_FRACTIONS = (0.0, 0.25, 0.5, 0.75)
DEFAULT_THRESHOLD_FRACTIONS = (0.5, 0.75, 1.0)


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _rounded_count(fraction: float, count: int) -> int:
    return int(np.floor(fraction * count + 0.5))


def run_mm03b_experiment(
    *,
    n_blocks: int = 30,
    base_seed: int = 20261217,
    bank_sizes: Iterable[int] = (8, 16, 32, 64, 128),
    sparsities: Iterable[int] = DEFAULT_SPARSITIES,
    corruption_fractions: Iterable[float] = DEFAULT_CORRUPTION_FRACTIONS,
    threshold_fractions: Iterable[float] = DEFAULT_THRESHOLD_FRACTIONS,
    n_features: int = 128,
    n_targets: int = 8,
    output_dir: str | Path | None = None,
) -> dict[str, list[dict]]:
    """Sweep Willshaw coding sparsity around log2(N) under random interference.

    The target probes are fixed within each bank. All distractors are random
    fixed-sparsity patterns, matching the independent-pattern assumptions of
    classical capacity analyses more closely than the controlled-hard-negative
    MM-02B design.
    """
    if isinstance(n_blocks, bool) or not isinstance(n_blocks, int) or n_blocks < 1:
        raise ValueError("n_blocks must be a positive integer")
    if isinstance(n_features, bool) or not isinstance(n_features, int) or n_features < 2:
        raise ValueError("n_features must be an integer >= 2")
    if isinstance(n_targets, bool) or not isinstance(n_targets, int) or n_targets < 2:
        raise ValueError("n_targets must be an integer >= 2")
    sizes = tuple(int(x) for x in bank_sizes)
    ks = tuple(int(x) for x in sparsities)
    corruption = tuple(float(x) for x in corruption_fractions)
    thresholds = tuple(float(x) for x in threshold_fractions)
    if not sizes or tuple(sorted(set(sizes))) != sizes:
        raise ValueError("bank_sizes must be unique and increasing")
    if sizes[0] != n_targets or sizes[-1] > 128 or any(x % n_targets for x in sizes):
        raise ValueError("bank sizes must start at n_targets, be divisible by it, and <= 128")
    if not ks or tuple(sorted(set(ks))) != ks or any(not 1 <= k < n_features for k in ks):
        raise ValueError("sparsities must be unique, increasing, and in [1, n_features - 1]")
    if not corruption or tuple(sorted(set(corruption))) != corruption or any(not 0 <= x <= 1 for x in corruption):
        raise ValueError("corruption fractions must be unique, increasing, and in [0, 1]")
    if not thresholds or tuple(sorted(set(thresholds))) != thresholds or any(x <= 0 for x in thresholds):
        raise ValueError("threshold fractions must be positive, unique, and increasing")
    if any(sizes[-1] > comb(n_features, k) for k in ks):
        raise ValueError("largest bank exceeds the number of distinct patterns at a sparsity level")
    if any(_rounded_count(f, max(ks)) > n_features - max(ks) for f in corruption):
        raise ValueError("intrusion count exceeds inactive feature count")

    block_seeds = np.random.SeedSequence(base_seed).spawn(n_blocks)
    trial_rows: list[dict] = []
    network_rows: list[dict] = []
    block_rows: list[dict] = []

    for block, block_seed in enumerate(block_seeds):
        children = block_seed.spawn(len(ks) * 2)
        block_start = len(trial_rows)
        for k_index, k in enumerate(ks):
            bank_seed = int(children[2 * k_index].generate_state(1)[0])
            cue_seed = int(children[2 * k_index + 1].generate_state(1)[0])
            bank_rng = np.random.default_rng(bank_seed)
            cue_rng = np.random.default_rng(cue_seed)
            patterns = _make_unique_patterns(
                bank_rng, n_patterns=sizes[-1], n_features=n_features, n_active=k
            )
            cue_records = []
            for target_index in range(n_targets):
                target = patterns[target_index]
                for omission_fraction in corruption:
                    omissions = _rounded_count(omission_fraction, k)
                    for intrusion_fraction in corruption:
                        intrusions = _rounded_count(intrusion_fraction, k)
                        cue, removed, inserted = make_exact_corrupted_cue(
                            target, omissions=omissions, intrusions=intrusions, rng=cue_rng
                        )
                        cue_records.append((
                            target_index, target, omission_fraction,
                            intrusion_fraction, omissions, intrusions,
                            cue, removed, inserted,
                        ))
            for load in sizes:
                bank = patterns[:load]
                memory = WillshawAssociativeMemory(n_features=n_features).fit(bank)
                weights = memory.weights
                pair_probability = (
                    k * (k - 1) / (n_features * (n_features - 1))
                )
                expected_off_diagonal = (
                    1.0 - (1.0 - pair_probability) ** load
                )
                expected_density = (
                    n_features + n_features * (n_features - 1) * expected_off_diagonal
                ) / (n_features * n_features)
                network_rows.append({
                    "seed_block": block,
                    "n_active": k,
                    "bank_size": load,
                    "synapse_density": float(weights.mean()),
                    "expected_synapse_density_approx": expected_density,
                    "mean_stored_active_count": float(bank.sum(axis=1).mean()),
                })
                for (
                    target_index, target, omission_fraction, intrusion_fraction,
                    omissions, intrusions, cue, removed, inserted
                ) in cue_records:
                    scores = memory.activation_scores(cue)
                    cue_active = int(cue.sum())
                    packed_bank = np.packbits(bank, axis=1)
                    packed_cue = np.packbits(cue)
                    baseline_distances = _POPCOUNT[
                        np.bitwise_xor(packed_bank, packed_cue[None, :])
                    ].sum(axis=1, dtype=np.int64)
                    baseline_target_distance = int(baseline_distances[target_index])
                    baseline_minimum = int(baseline_distances.min())
                    baseline_ties = int(np.count_nonzero(baseline_distances == baseline_minimum))
                    baseline_target_is_min = baseline_target_distance == baseline_minimum
                    for threshold_fraction in thresholds:
                        threshold = max(1, int(np.ceil(threshold_fraction * cue_active)))
                        reconstructed = scores >= threshold
                        tp = int(np.count_nonzero(reconstructed & target))
                        fp = int(np.count_nonzero(reconstructed & ~target))
                        fn = int(np.count_nonzero(~reconstructed & target))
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
                        minimum = int(distances.min())
                        tie_count = int(np.count_nonzero(distances == minimum))
                        target_is_min = target_distance == minimum
                        distractor_distances = np.delete(distances, target_index)
                        trial_rows.append({
                            "seed_block": block,
                            "n_active": k,
                            "encoder": f"willshaw_k{k}",
                            "bank_size": load,
                            "target_index": target_index,
                            "omission_fraction": omission_fraction,
                            "intrusion_fraction": intrusion_fraction,
                            "omissions": omissions,
                            "intrusions": intrusions,
                            "threshold_fraction": threshold_fraction,
                            "threshold": threshold,
                            "cue_active_count": cue_active,
                            "output_active_count": int(reconstructed.sum()),
                            "precision": precision,
                            "recall": recall,
                            "f1": f1,
                            "jaccard": jaccard,
                            "normalized_hamming": float(
                                np.count_nonzero(reconstructed != target) / n_features
                            ),
                            "exact_reconstruction": int(np.array_equal(reconstructed, target)),
                            "unique_correct": int(target_is_min and tie_count == 1),
                            "tie_aware_target_hit": int(target_is_min),
                            "ambiguous_minimum": int(tie_count > 1),
                            "target_distance": target_distance,
                            "nearest_distractor_margin": (
                                int(distractor_distances.min()) - target_distance
                            ),
                            "baseline_unique_correct": int(
                                baseline_target_is_min and baseline_ties == 1
                            ),
                            "baseline_tie_aware_target_hit": int(baseline_target_is_min),
                            "removed_indices": ";".join(map(str, removed)),
                            "inserted_indices": ";".join(map(str, inserted)),
                        })
        block_rows.append({
            "seed_block": block,
            "n_trials": len(trial_rows) - block_start,
        })

    metadata = {
        "study": "MM-03B",
        "model": "Willshaw-style binary auto-associative network",
        "n_blocks": n_blocks,
        "base_seed": base_seed,
        "n_features": n_features,
        "n_targets": n_targets,
        "bank_sizes": list(sizes),
        "sparsities": list(ks),
        "corruption_fractions": list(corruption),
        "threshold_fractions": list(thresholds),
        "theoretical_reference": "classical Willshaw threshold analysis suggests M approximately log2(N) near its idealized capacity limit",
        "independent_replication_unit": "seed_block",
        "expected_trial_count": (
            n_blocks * len(ks) * n_targets * len(corruption) ** 2
            * len(sizes) * len(thresholds)
        ),
    }
    result = {
        "trials": trial_rows,
        "network": network_rows,
        "blocks": block_rows,
        "metadata": [metadata],
    }
    if output_dir is not None:
        directory = Path(output_dir)
        for key, rows in result.items():
            _write_rows(directory / f"mm03b_{key}.csv", rows)
    return result
