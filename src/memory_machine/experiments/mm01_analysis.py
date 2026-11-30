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
            "interval_status": (
                "computed" if len(cells) >= 2 else "insufficient blocks; degenerate interval"
            ),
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



def write_mm01_overlap_plot(
    analysis: dict[str, list[dict]],
    output_path: str | Path,
) -> Path:
    """Write an SVG of mean output distance against realized overlap.

    Error bars show the percentile-bootstrap interval over seed-block means.
    The function uses only the Python standard library so plotting does not add
    a runtime dependency to the research package.
    """
    from html import escape

    rows = analysis.get("across_block_curve")
    if not rows:
        raise ValueError("analysis must contain a non-empty across_block_curve")
    required = {
        "encoder", "realized_input_overlap", "mean_normalized_hamming_distance",
        "ci95_lower_normalized_hamming_distance",
        "ci95_upper_normalized_hamming_distance", "n_blocks",
    }
    grouped: dict[str, list[dict]] = {}
    for index, row in enumerate(rows):
        missing = required.difference(row)
        if missing:
            raise ValueError(f"curve row {index} is missing fields: {sorted(missing)}")
        x = float(row["realized_input_overlap"])
        y = float(row["mean_normalized_hamming_distance"])
        lower = float(row["ci95_lower_normalized_hamming_distance"])
        upper = float(row["ci95_upper_normalized_hamming_distance"])
        if not all(np.isfinite(value) for value in (x, y, lower, upper)):
            raise ValueError(f"curve row {index} contains a non-finite value")
        if not (0.0 <= x <= 1.0 and 0.0 <= lower <= y <= upper <= 1.0):
            raise ValueError(f"curve row {index} contains values outside [0, 1]")
        grouped.setdefault(str(row["encoder"]), []).append(row)

    width, height = 820, 540
    left, top, plot_width, plot_height = 88, 58, 520, 380
    right = left + plot_width
    bottom = top + plot_height
    colors = ("#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2")

    def sx(value: float) -> float:
        return left + value * plot_width

    def sy(value: float) -> float:
        return top + (1.0 - value) * plot_height

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="410" y="28" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="600">MM-01: output distance by realized input overlap</text>',
    ]
    for tick in range(6):
        value = tick / 5
        x, y = sx(value), sy(value)
        parts.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{bottom}" stroke="#e5e7eb"/>')
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{x:.2f}" y="{bottom + 24}" text-anchor="middle" font-family="sans-serif" font-size="12">{value:.1f}</text>')
        parts.append(f'<text x="{left - 14}" y="{y + 4:.2f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.1f}</text>')
    parts.extend([
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#111827" stroke-width="1.4"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#111827" stroke-width="1.4"/>',
        f'<text x="{left + plot_width / 2}" y="{height - 48}" text-anchor="middle" font-family="sans-serif" font-size="14">Realized input overlap (shared active features / 16)</text>',
        f'<text x="22" y="{top + plot_height / 2}" transform="rotate(-90 22 {top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" font-size="14">Mean normalized output Hamming distance</text>',
    ])

    for series_index, (encoder, values) in enumerate(sorted(grouped.items())):
        color = colors[series_index % len(colors)]
        values = sorted(values, key=lambda row: float(row["realized_input_overlap"]))
        points = []
        for row in values:
            x_value = float(row["realized_input_overlap"])
            y_value = float(row["mean_normalized_hamming_distance"])
            lower = float(row["ci95_lower_normalized_hamming_distance"])
            upper = float(row["ci95_upper_normalized_hamming_distance"])
            x, y = sx(x_value), sy(y_value)
            y_low, y_high = sy(lower), sy(upper)
            points.append(f"{x:.2f},{y:.2f}")
            tooltip = escape(
                f'{encoder}; overlap={x_value:.4f}; mean distance={y_value:.4f}; '
                f'95% CI=[{lower:.4f}, {upper:.4f}]; blocks={row["n_blocks"]}'
            )
            parts.append(f'<line x1="{x:.2f}" y1="{y_high:.2f}" x2="{x:.2f}" y2="{y_low:.2f}" stroke="{color}" stroke-width="1.6"/>')
            parts.append(f'<line x1="{x - 5:.2f}" y1="{y_high:.2f}" x2="{x + 5:.2f}" y2="{y_high:.2f}" stroke="{color}" stroke-width="1.6"/>')
            parts.append(f'<line x1="{x - 5:.2f}" y1="{y_low:.2f}" x2="{x + 5:.2f}" y2="{y_low:.2f}" stroke="{color}" stroke-width="1.6"/>')
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="{color}"><title>{tooltip}</title></circle>')
        if len(points) > 1:
            parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')

    legend_x, legend_y = 640, 92
    for index, encoder in enumerate(sorted(grouped)):
        y = legend_y + index * 28
        color = colors[index % len(colors)]
        parts.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 24}" y2="{y}" stroke="{color}" stroke-width="2.5"/>')
        parts.append(f'<circle cx="{legend_x + 12}" cy="{y}" r="3.5" fill="{color}"/>')
        parts.append(f'<text x="{legend_x + 34}" y="{y + 4}" font-family="sans-serif" font-size="12">{escape(encoder)}</text>')
    parts.extend([
        f'<text x="{legend_x}" y="{legend_y + len(grouped) * 28 + 12}" font-family="sans-serif" font-size="10" fill="#4b5563">Bars: 95% block-bootstrap CI</text>',
        f'<text x="{legend_x}" y="{legend_y + len(grouped) * 28 + 28}" font-family="sans-serif" font-size="10" fill="#4b5563">Points: equal-weight block means</text>',
        f'<text x="{legend_x}" y="{legend_y + len(grouped) * 28 + 44}" font-family="sans-serif" font-size="10" fill="#4b5563">See CSV for contributing block counts</text>',
        '</svg>',
    ])
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\\n".join(parts) + "\\n", encoding="utf-8")
    return path
