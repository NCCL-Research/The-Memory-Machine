"""Held-out threshold calibration for the MM-03B sparsity sweep."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np

CALIBRATION_METRICS = (
    "f1", "precision", "recall", "exact_reconstruction",
    "unique_correct", "baseline_unique_correct",
)


def _bootstrap_ci(
    values: np.ndarray, *, rng: np.random.Generator, n_bootstrap: int
) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        value = float(values[0])
        return value, value
    indices = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def calibrate_mm03b_thresholds(
    result: dict[str, list[dict]],
    *,
    test_blocks: Iterable[int] | None = None,
    n_bootstrap: int = 5_000,
    bootstrap_seed: int = 20261218,
    output_dir: str | Path | None = None,
) -> dict[str, list[dict]]:
    """Choose one threshold per sparsity on calibration blocks, test on held-out.

    By default, every third seed block is held out and the remaining blocks
    calibrate the threshold. Selection maximizes mean block-level F1 averaged
    over all bank loads and corruption conditions; ties select the higher
    threshold fraction. Held-out metrics are then computed without retuning.
    """
    trials = result.get("trials")
    if not trials:
        raise ValueError("result must contain non-empty MM-03B trial rows")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    blocks = sorted({int(row["seed_block"]) for row in trials})
    held_out = (
        sorted({block for block in blocks if block % 3 == 0})
        if test_blocks is None else sorted(set(int(x) for x in test_blocks))
    )
    calibration = sorted(set(blocks) - set(held_out))
    if not held_out or not calibration or set(held_out) - set(blocks):
        raise ValueError("calibration and test splits must both be non-empty and valid")
    rng = np.random.default_rng(bootstrap_seed)

    # Per-block F1 for each sparsity and threshold, averaged across all loads/cues.
    calibration_values: dict[tuple[int, float], dict[int, list[float]]] = {}
    for row in trials:
        block = int(row["seed_block"])
        if block not in calibration:
            continue
        key = (int(row["n_active"]), float(row["threshold_fraction"]))
        calibration_values.setdefault(key, {}).setdefault(block, []).append(
            float(row["f1"])
        )
    calibration_summary = []
    selected_thresholds: dict[int, float] = {}
    for k in sorted({key[0] for key in calibration_values}):
        candidates = []
        for (active, fraction), by_block in calibration_values.items():
            if active != k:
                continue
            block_means = np.asarray([
                float(np.mean(by_block[block])) for block in sorted(by_block)
            ])
            mean_f1 = float(block_means.mean())
            calibration_summary.append({
                "n_active": k,
                "threshold_fraction": fraction,
                "calibration_mean_f1": mean_f1,
                "n_calibration_blocks": len(block_means),
            })
            candidates.append((mean_f1, fraction))
        # Deterministic tie-break: prefer the more conservative higher threshold.
        selected_thresholds[k] = max(candidates, key=lambda item: (item[0], item[1]))[1]

    held_out_rows = [
        row for row in trials if int(row["seed_block"]) in held_out
    ]
    grouped: dict[tuple[int, int], dict[int, dict[str, list[float]]]] = {}
    for row in held_out_rows:
        k = int(row["n_active"])
        if float(row["threshold_fraction"]) != selected_thresholds[k]:
            continue
        key = (k, int(row["bank_size"]))
        block = int(row["seed_block"])
        bucket = grouped.setdefault(key, {}).setdefault(
            block, {metric: [] for metric in CALIBRATION_METRICS}
        )
        for metric in CALIBRATION_METRICS:
            bucket[metric].append(float(row[metric]))

    holdout_summary = []
    for (k, load), by_block in sorted(grouped.items()):
        block_means = {
            block: {
                metric: float(np.mean(values[metric]))
                for metric in CALIBRATION_METRICS
            }
            for block, values in by_block.items()
        }
        row = {
            "n_active": k,
            "bank_size": load,
            "selected_threshold_fraction": selected_thresholds[k],
            "n_test_blocks": len(block_means),
        }
        for metric in CALIBRATION_METRICS:
            values = np.asarray([
                block_means[block][metric] for block in sorted(block_means)
            ])
            low, high = _bootstrap_ci(values, rng=rng, n_bootstrap=n_bootstrap)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        differences = np.asarray([
            block_means[block]["unique_correct"]
            - block_means[block]["baseline_unique_correct"]
            for block in sorted(block_means)
        ])
        low, high = _bootstrap_ci(differences, rng=rng, n_bootstrap=n_bootstrap)
        row["selection_delta_vs_nearest_baseline"] = float(differences.mean())
        row["selection_delta_ci_low"] = low
        row["selection_delta_ci_high"] = high
        holdout_summary.append(row)

    output = {
        "calibration_summary": calibration_summary,
        "holdout_summary": holdout_summary,
        "split": [{
            "calibration_blocks": ";".join(map(str, calibration)),
            "test_blocks": ";".join(map(str, held_out)),
            "n_calibration_blocks": len(calibration),
            "n_test_blocks": len(held_out),
            "selection_rule": "maximize calibration mean block-level F1 across all loads and cue conditions; ties prefer higher threshold",
        }],
    }
    if output_dir is not None:
        directory = Path(output_dir)
        for name, rows in output.items():
            path = directory / f"mm03b_{name}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return output
