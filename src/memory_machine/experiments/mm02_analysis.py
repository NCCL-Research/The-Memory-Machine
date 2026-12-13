"""Seed-block-aware summaries and paired contrasts for MM-02."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

METRICS = (
    "unique_correct",
    "tie_aware_target_hit",
    "ambiguous_minimum",
    "target_distance",
    "nearest_distractor_margin",
    "encoded_cue_active_count",
)


def _bootstrap_mean_ci(
    values: np.ndarray, *, rng: np.random.Generator, n_bootstrap: int
) -> tuple[float, float]:
    """Percentile CI for the mean, resampling independent seed blocks."""
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        value = float(values[0])
        return value, value
    indices = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _summarize_group(
    block_values: dict[int, dict[str, list[float]]],
    *,
    rng: np.random.Generator,
    n_bootstrap: int,
    keys: dict[str, Any],
) -> tuple[dict, list[dict]]:
    block_rows = []
    summary = dict(keys)
    for metric in METRICS:
        values = [
            float(np.mean(block_values[b][metric]))
            for b in sorted(block_values)
            if block_values[b][metric]
        ]
        array = np.asarray(values, dtype=np.float64)
        if metric == "nearest_distractor_margin" and not values:
            summary[f"{metric}_mean"] = None
            summary[f"{metric}_ci_low"] = None
            summary[f"{metric}_ci_high"] = None
        else:
            low, high = _bootstrap_mean_ci(
                array, rng=rng, n_bootstrap=n_bootstrap
            )
            summary[f"{metric}_mean"] = float(array.mean())
            summary[f"{metric}_ci_low"] = low
            summary[f"{metric}_ci_high"] = high
        for block in sorted(block_values):
            row = {
                **keys,
                "seed_block": block,
                "metric": metric,
                "mean": (
                    float(np.mean(block_values[block][metric]))
                    if block_values[block][metric] else None
                ),
                "n_trials": len(block_values[block][metric]),
            }
            block_rows.append(row)
    summary["n_seed_blocks"] = len(block_values)
    return summary, block_rows


def _paired_contrast(
    left: dict[int, float],
    right: dict[int, float],
    *,
    rng: np.random.Generator,
    n_bootstrap: int,
    keys: dict[str, Any],
) -> dict:
    shared = sorted(set(left) & set(right))
    differences = np.asarray([left[b] - right[b] for b in shared], dtype=np.float64)
    low, high = _bootstrap_mean_ci(
        differences, rng=rng, n_bootstrap=n_bootstrap
    )
    return {
        **keys,
        "n_seed_blocks": len(shared),
        "mean_difference": float(differences.mean()) if len(differences) else None,
        "ci_low": low if len(differences) else None,
        "ci_high": high if len(differences) else None,
    }


def summarize_mm02_results(
    result: dict[str, list[dict]],
    *,
    bootstrap_seed: int = 20261214,
    n_bootstrap: int = 10_000,
    output_dir: str | Path | None = None,
) -> dict[str, list[dict]]:
    """Aggregate trial data within seed blocks, then bootstrap whole blocks.

    Produces cell summaries, long-form block summaries, and prespecified paired
    contrasts: 128-vs-8 load, each positive intrusion count vs zero at fixed d,
    and each transformed encoder vs identity in the same design cell.
    """
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    trials = result.get("trials")
    if not trials:
        raise ValueError("result must contain non-empty trial rows")
    rng = np.random.default_rng(bootstrap_seed)
    cell_groups: dict[tuple, dict[int, dict[str, list[float]]]] = {}
    key_names = ("encoder", "bank_size", "omissions", "intrusions")
    for row in trials:
        key = tuple(row[name] for name in key_names)
        block = int(row["seed_block"])
        bucket = cell_groups.setdefault(
            key, {}
        ).setdefault(block, {metric: [] for metric in METRICS})
        for metric in METRICS:
            value = row.get(metric)
            if value is not None:
                bucket[metric].append(float(value))
    cell_summaries: list[dict] = []
    block_summaries: list[dict] = []
    cell_block_means: dict[tuple, dict[int, float]] = {}
    for key in sorted(cell_groups):
        values = cell_groups[key]
        keys = dict(zip(key_names, key))
        summary, blocks = _summarize_group(
            values, rng=rng, n_bootstrap=n_bootstrap, keys=keys
        )
        cell_summaries.append(summary)
        block_summaries.extend(blocks)
        cell_block_means[key] = {
            block: float(np.mean(metrics["unique_correct"]))
            for block, metrics in values.items()
            if metrics["unique_correct"]
        }

    contrasts: list[dict] = []
    encoders = sorted({key[0] for key in cell_groups})
    loads = sorted({int(key[1]) for key in cell_groups})
    ds = sorted({int(key[2]) for key in cell_groups})
    ins = sorted({int(key[3]) for key in cell_groups})
    if 8 in loads and 128 in loads:
        for encoder in encoders:
            for d in ds:
                for i in ins:
                    high = (encoder, 128, d, i)
                    low = (encoder, 8, d, i)
                    if high in cell_block_means and low in cell_block_means:
                        contrasts.append(_paired_contrast(
                            cell_block_means[high], cell_block_means[low],
                            rng=rng, n_bootstrap=n_bootstrap,
                            keys={"contrast": "load_128_minus_8", "encoder": encoder,
                                  "omissions": d, "intrusions": i},
                        ))
    if 0 in ins:
        for encoder in encoders:
            for load in loads:
                for d in ds:
                    baseline = (encoder, load, d, 0)
                    for i in ins:
                        if i == 0:
                            continue
                        exposed = (encoder, load, d, i)
                        if exposed in cell_block_means and baseline in cell_block_means:
                            contrasts.append(_paired_contrast(
                                cell_block_means[exposed], cell_block_means[baseline],
                                rng=rng, n_bootstrap=n_bootstrap,
                                keys={"contrast": "intrusion_i_minus_0", "encoder": encoder,
                                      "bank_size": load, "omissions": d, "intrusions": i},
                            ))
    if "identity" in encoders:
        for encoder in encoders:
            if encoder == "identity":
                continue
            for load in loads:
                for d in ds:
                    for i in ins:
                        transformed = (encoder, load, d, i)
                        identity = ("identity", load, d, i)
                        if transformed in cell_block_means and identity in cell_block_means:
                            contrasts.append(_paired_contrast(
                                cell_block_means[transformed], cell_block_means[identity],
                                rng=rng, n_bootstrap=n_bootstrap,
                                keys={"contrast": "encoder_minus_identity",
                                      "encoder": encoder, "bank_size": load,
                                      "omissions": d, "intrusions": i},
                            ))
    overall_groups: dict[tuple[str, int], dict[int, dict[str, list[float]]]] = {}
    for row in trials:
        key = (row["encoder"], int(row["bank_size"]))
        block = int(row["seed_block"])
        bucket = overall_groups.setdefault(
            key, {}
        ).setdefault(block, {metric: [] for metric in METRICS})
        for metric in METRICS:
            value = row.get(metric)
            if value is not None:
                bucket[metric].append(float(value))
    overall_summaries: list[dict] = []
    overall_block_summaries: list[dict] = []
    for key in sorted(overall_groups):
        values = overall_groups[key]
        summary, blocks = _summarize_group(
            values, rng=rng, n_bootstrap=n_bootstrap,
            keys={"encoder": key[0], "bank_size": key[1], "scope": "all_cue_conditions"},
        )
        overall_summaries.append(summary)
        overall_block_summaries.extend(blocks)

    output = {
        "cell_summaries": cell_summaries,
        "block_summaries": block_summaries,
        "contrasts": contrasts,
        "overall_summaries": overall_summaries,
        "overall_block_summaries": overall_block_summaries,
    }
    if output_dir is not None:
        directory = Path(output_dir)
        for name, rows in output.items():
            if not rows:
                continue
            path = directory / f"mm02_{name}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="", encoding="utf-8") as handle:
                fieldnames = list(dict.fromkeys(name for row in rows for name in row))
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
    return output
