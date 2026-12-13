"""Seed-block-aware analysis for MM-03 associative reconstruction."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

METRICS = (
    "precision",
    "recall",
    "f1",
    "jaccard",
    "normalized_hamming",
    "exact_reconstruction",
    "unique_correct",
    "tie_aware_target_hit",
    "ambiguous_minimum",
    "output_active_count",
    "baseline_unique_correct",
    "baseline_tie_aware_target_hit",
)


def _ci(values: np.ndarray, rng: np.random.Generator, n_bootstrap: int) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        value = float(values[0])
        return value, value
    sample_indices = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    means = values[sample_indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _contrast(
    left: dict[int, float],
    right: dict[int, float],
    *,
    rng: np.random.Generator,
    n_bootstrap: int,
    keys: dict[str, Any],
) -> dict:
    shared = sorted(set(left) & set(right))
    differences = np.asarray([left[b] - right[b] for b in shared], dtype=np.float64)
    low, high = _ci(differences, rng, n_bootstrap)
    return {
        **keys,
        "n_seed_blocks": len(shared),
        "mean_difference": float(differences.mean()) if len(differences) else None,
        "ci_low": low if len(differences) else None,
        "ci_high": high if len(differences) else None,
    }


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_mm03_results(
    result: dict[str, list[dict]],
    *,
    bootstrap_seed: int = 20261216,
    n_bootstrap: int = 2_000,
    output_dir: str | Path | None = None,
) -> dict[str, list[dict]]:
    """Summarize trial metrics after averaging within independent seed blocks."""
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    trials = result.get("trials")
    if not trials:
        raise ValueError("result must contain non-empty trial rows")
    rng = np.random.default_rng(bootstrap_seed)
    key_names = (
        "encoder", "bank_size", "omissions", "intrusions", "threshold_fraction"
    )
    groups: dict[tuple, dict[int, dict[str, list[float]]]] = {}
    for row in trials:
        key = tuple(row[name] for name in key_names)
        block = int(row["seed_block"])
        bucket = groups.setdefault(key, {}).setdefault(
            block, {metric: [] for metric in METRICS}
        )
        for metric in METRICS:
            bucket[metric].append(float(row[metric]))

    cell_summaries: list[dict] = []
    block_summaries: list[dict] = []
    block_means: dict[tuple, dict[int, dict[str, float]]] = {}
    for key in sorted(groups):
        block_data = groups[key]
        key_fields = dict(zip(key_names, key))
        summary = dict(key_fields)
        block_means[key] = {}
        for metric in METRICS:
            per_block = {
                block: float(np.mean(values[metric]))
                for block, values in block_data.items()
            }
            values = np.asarray([per_block[b] for b in sorted(per_block)])
            low, high = _ci(values, rng, n_bootstrap)
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_ci_low"] = low
            summary[f"{metric}_ci_high"] = high
            for block, mean in per_block.items():
                block_summaries.append({
                    **key_fields,
                    "seed_block": block,
                    "metric": metric,
                    "mean": mean,
                    "n_trials": len(block_data[block][metric]),
                })
            for block, value in per_block.items():
                block_means[key].setdefault(block, {})[metric] = value
        summary["n_seed_blocks"] = len(block_data)
        cell_summaries.append(summary)

    # Aggregate across the full, balanced cue grid within each seed block.
    overall_groups: dict[tuple, dict[int, dict[str, list[float]]]] = {}
    for row in trials:
        key = (row["encoder"], row["bank_size"], row["threshold_fraction"])
        block = int(row["seed_block"])
        bucket = overall_groups.setdefault(
            key, {}
        ).setdefault(block, {metric: [] for metric in METRICS})
        for metric in METRICS:
            bucket[metric].append(float(row[metric]))
    overall_summaries: list[dict] = []
    overall_block_means: dict[tuple, dict[int, dict[str, float]]] = {}
    for key in sorted(overall_groups):
        data = overall_groups[key]
        fields = {"encoder": key[0], "bank_size": key[1], "threshold_fraction": key[2]}
        summary = dict(fields)
        overall_block_means[key] = {}
        for metric in METRICS:
            per_block = {
                block: float(np.mean(values[metric]))
                for block, values in data.items()
            }
            values = np.asarray([per_block[b] for b in sorted(per_block)])
            low, high = _ci(values, rng, n_bootstrap)
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_ci_low"] = low
            summary[f"{metric}_ci_high"] = high
            for block, value in per_block.items():
                overall_block_means[key].setdefault(block, {})[metric] = value
        summary["n_seed_blocks"] = len(data)
        overall_summaries.append(summary)

    contrasts: list[dict] = []
    # Load effect on reconstruction F1, paired within seed blocks.
    encoders = sorted({key[0] for key in groups})
    thresholds = sorted({float(key[4]) for key in groups})
    ds = sorted({int(key[2]) for key in groups})
    ins = sorted({int(key[3]) for key in groups})
    loads = sorted({int(key[1]) for key in groups})
    if 8 in loads and 128 in loads:
        for encoder in encoders:
            for fraction in thresholds:
                for d in ds:
                    for i in ins:
                        high = (encoder, 128, d, i, fraction)
                        low = (encoder, 8, d, i, fraction)
                        if high in block_means and low in block_means:
                            left = {b: m["f1"] for b, m in block_means[high].items()}
                            right = {b: m["f1"] for b, m in block_means[low].items()}
                            contrasts.append(_contrast(
                                left, right, rng=rng, n_bootstrap=n_bootstrap,
                                keys={"contrast": "f1_load_128_minus_8",
                                      "encoder": encoder, "threshold_fraction": fraction,
                                      "omissions": d, "intrusions": i},
                            ))
    # Does the associative output improve target selection over the original cue?
    for key, by_block in block_means.items():
        encoder, load, d, i, fraction = key
        left = {b: m["unique_correct"] for b, m in by_block.items()}
        right = {b: m["baseline_unique_correct"] for b, m in by_block.items()}
        contrasts.append(_contrast(
            left, right, rng=rng, n_bootstrap=n_bootstrap,
            keys={"contrast": "willshaw_output_selection_minus_cue_nearest",
                  "encoder": encoder, "bank_size": load, "omissions": d,
                  "intrusions": i, "threshold_fraction": fraction},
        ))

    output = {
        "cell_summaries": cell_summaries,
        "block_summaries": block_summaries,
        "overall_summaries": overall_summaries,
        "contrasts": contrasts,
    }
    if output_dir is not None:
        directory = Path(output_dir)
        for name, rows in output.items():
            _write_rows(directory / f"mm03_{name}.csv", rows)
    return output
