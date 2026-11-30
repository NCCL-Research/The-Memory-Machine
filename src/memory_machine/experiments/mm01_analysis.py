"""Block-aware MM-01 analysis using realized input overlap.

The seed block, not the individual pair, is the replication unit for
across-block uncertainty. Target retention probability is retained in the raw
data but is not used as a proxy for realized overlap.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np


_METRICS = (
    "normalized_hamming_distance",
    "jaccard_similarity",
    "reference_output_active",
    "comparison_output_active",
)


def _validate_rows(
    pair_results: Iterable[dict],
    *,
    n_active: int,
) -> list[dict]:
    if isinstance(n_active, bool) or not isinstance(n_active, int) or n_active < 1:
        raise ValueError("n_active must be a positive integer")
    rows = list(pair_results)
    if not rows:
        raise ValueError("pair_results must contain at least one row")

    required = {
        "block", "encoder", "shared_active", "realized_input_overlap",
        *_METRICS,
    }
    for index, row in enumerate(rows):
        missing = required.difference(row)
        if missing:
            raise ValueError(f"row {index} is missing required fields: {sorted(missing)}")
        block = row["block"]
        shared = row["shared_active"]
        if isinstance(block, bool) or not isinstance(block, (int, np.integer)) or block < 0:
            raise ValueError(f"row {index} has an invalid block")
        if isinstance(shared, bool) or not isinstance(shared, (int, np.integer)):
            raise ValueError(f"row {index} has an invalid shared_active count")
        if not 0 <= shared <= n_active:
            raise ValueError(f"row {index} shared_active is outside [0, n_active]")
        overlap = float(row["realized_input_overlap"])
        if not np.isfinite(overlap) or not np.isclose(overlap, shared / n_active):
            raise ValueError(f"row {index} realized overlap disagrees with shared_active")
        if not isinstance(row["encoder"], str) or not row["encoder"]:
            raise ValueError(f"row {index} has an invalid encoder")
        for metric in _METRICS:
            value = float(row[metric])
            if not np.isfinite(value):
                raise ValueError(f"row {index} has a non-finite {metric}")
            if metric in ("normalized_hamming_distance", "jaccard_similarity"):
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"row {index} {metric} is outside [0, 1]")
            elif value < 0:
                raise ValueError(f"row {index} {metric} cannot be negative")
    return rows


def analyze_mm01_by_realized_overlap(
    pair_results: Iterable[dict],
    *,
    n_active: int = 16,
    bootstrap_samples: int = 10_000,
    seed: int = 20261130,
) -> dict[str, list[dict]]:
    """Summarize pair outcomes by realized overlap and independent seed block.

    First, pair-level observations are summarized within each
    (encoder, realized shared-feature count, seed block) cell. Across-block
    point estimates then give each available seed block equal weight.
    Percentile bootstrap intervals resample those block means, never individual
    pairs. Cells with fewer than two contributing blocks receive a degenerate
    interval and report their block count explicitly.
    """
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int):
        raise TypeError("bootstrap_samples must be an integer")
    if bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be at least 100")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    rows = _validate_rows(pair_results, n_active=n_active)
    grouped: dict[tuple[str, int, int], list[dict]] = {}
    for row in rows:
        key = (row["encoder"], int(row["shared_active"]), int(row["block"]))
        grouped.setdefault(key, []).append(row)

    block_rows: list[dict] = []
    for (encoder, shared, block), cell in sorted(grouped.items()):
        summary = {
            "encoder": encoder,
            "shared_active": shared,
            "realized_input_overlap": shared / n_active,
            "block": block,
            "n_pairs": len(cell),
        }
        for metric in _METRICS:
            values = np.asarray([float(row[metric]) for row in cell], dtype=np.float64)
            summary[f"mean_{metric}"] = float(np.mean(values))
            summary[f"sd_{metric}"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        block_rows.append(summary)

    across_rows: list[dict] = []
    rng = np.random.default_rng(int(seed))
    across_groups: dict[tuple[str, int], list[dict]] = {}
    for row in block_rows:
        across_groups.setdefault((row["encoder"], row["shared_active"]), []).append(row)

    for (encoder, shared), cells in sorted(across_groups.items()):
        summary = {
            "encoder": encoder,
            "shared_active": shared,
            "realized_input_overlap": shared / n_active,
            "n_blocks": len(cells),
            "n_pairs": int(sum(cell["n_pairs"] for cell in cells)),
            "interval_method": "95% percentile bootstrap over seed-block means",
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": int(seed),
        }
        for metric in _METRICS:
            values = np.asarray([cell[f"mean_{metric}"] for cell in cells], dtype=np.float64)
            summary[f"mean_{metric}"] = float(np.mean(values))
            summary[f"sd_between_blocks_{metric}"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
            if len(values) < 2:
                lower = upper = float(values[0])
            else:
                indices = rng.integers(0, len(values), size=(bootstrap_samples, len(values)))
                bootstrap_means = np.mean(values[indices], axis=1)
                lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
            summary[f"ci95_lower_{metric}"] = float(lower)
            summary[f"ci95_upper_{metric}"] = float(upper)
        across_rows.append(summary)

    return {"block_curve": block_rows, "across_block_curve": across_rows}


def write_mm01_overlap_analysis(
    analysis: dict[str, list[dict]],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write block-level and across-block realized-overlap analysis CSVs."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = (
        ("mm01_realized_overlap_block_curve.csv", analysis["block_curve"]),
        ("mm01_realized_overlap_across_blocks.csv", analysis["across_block_curve"]),
    )
    paths: list[Path] = []
    for filename, rows in outputs:
        if not rows:
            raise ValueError(f"refusing to write empty analysis file: {filename}")
        path = destination / filename
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        paths.append(path)
    return paths[0], paths[1]
