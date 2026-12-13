"""Behavioral exact-match analysis for public paired-associate recall event files.

Only aggregate outcomes are exported. Subject identifiers and raw word strings
are used transiently for grouping/scoring and are never written to outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import urllib.request
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

DATASET_REPO = "OpenNeuroDatasets/ds005059"
DATASET_BRANCH = "main"
PLACEHOLDERS = {"", "n/a", "na", "none", "null", "<>", "-999"}


def _normalise_word(value: str | None) -> str:
    if value is None:
        return ""
    return unicodedata.normalize("NFKC", value).casefold().strip()


def _download_event_files(destination: Path) -> list[Path]:
    """Download only small BIDS events TSVs, never imaging or signal files."""
    api_url = (
        f"https://api.github.com/repos/{DATASET_REPO}/git/trees/"
        f"{DATASET_BRANCH}?recursive=1"
    )
    request = urllib.request.Request(
        api_url, headers={"User-Agent": "The-Memory-Machine-MM04"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        tree = json.loads(response.read().decode("utf-8"))["tree"]
    paths = [
        item["path"] for item in tree
        if item.get("type") == "blob" and item["path"].endswith("_events.tsv")
    ]
    downloaded = []
    for relative in paths:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        raw_url = (
            f"https://raw.githubusercontent.com/{DATASET_REPO}/"
            f"{DATASET_BRANCH}/{relative}"
        )
        request = urllib.request.Request(
            raw_url, headers={"User-Agent": "The-Memory-Machine-MM04"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            target.write_bytes(response.read())
        downloaded.append(target)
    return downloaded


def _float_or_none(value: str | None) -> float | None:
    try:
        result = float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    rng: np.random.Generator,
    n_bootstrap: int,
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


def analyze_paired_associate_events(
    event_files: Iterable[str | Path],
    *,
    bootstrap_seed: int = 20261219,
    n_bootstrap: int = 10_000,
) -> dict[str, list[dict]]:
    """Score first and any exact cued-recall response, clustering by participant."""
    files = sorted(Path(path) for path in event_files)
    if not files:
        raise ValueError("no events.tsv files were supplied")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")

    subject_trials: dict[str, list[dict]] = defaultdict(list)
    counts = {
        "n_event_files": len(files),
        "n_files_with_probes": 0,
        "n_files_without_probes": 0,
        "n_probe_trials": 0,
        "n_response_events": 0,
        "n_scorable_probes": 0,
        "n_first_response_exact": 0,
        "n_any_response_exact": 0,
        "n_missing_response": 0,
        "n_multi_response_probes": 0,
        "n_unscorable_probes": 0,
        "n_orphan_response_events": 0,
    }

    for path in files:
        subject_match = re.search(r"(sub-[^/\\]+)", str(path).replace("\\", "/"))
        subject = subject_match.group(1) if subject_match else path.parent.name
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        probes = [row for row in rows if row.get("trial_type") == "TEST_PROBE"]
        responses = [row for row in rows if row.get("trial_type") == "REC_EVENT"]
        counts["n_response_events"] += len(responses)
        if not probes:
            counts["n_files_without_probes"] += 1
            continue
        counts["n_files_with_probes"] += 1
        counts["n_probe_trials"] += len(probes)

        grouped_responses: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for response in responses:
            key = (response.get("list", ""), response.get("probepos", ""))
            grouped_responses[key].append(response)
        matched_response_count = 0
        for probe in probes:
            key = (probe.get("list", ""), probe.get("probepos", ""))
            probe_responses = grouped_responses.get(key, [])
            matched_response_count += len(probe_responses)
            probe_responses.sort(
                key=lambda row: (
                    _float_or_none(row.get("onset"))
                    if _float_or_none(row.get("onset")) is not None
                    else float("inf")
                )
            )
            cue = _normalise_word(probe.get("probe_word"))
            word_a = _normalise_word(probe.get("study_1"))
            word_b = _normalise_word(probe.get("study_2"))
            if cue == word_a and word_b not in PLACEHOLDERS:
                target = word_b
            elif cue == word_b and word_a not in PLACEHOLDERS:
                target = word_a
            else:
                target = ""
            if not target:
                counts["n_unscorable_probes"] += 1
                continue

            event_words = [
                _normalise_word(row.get("resp_word"))
                for row in probe_responses
            ]
            valid_response_words = [
                word for word in event_words if word not in PLACEHOLDERS
            ]
            first_event_word = event_words[0] if event_words else ""
            first_correct = int(first_event_word == target)
            any_correct = int(any(word == target for word in valid_response_words))
            if not valid_response_words:
                counts["n_missing_response"] += 1
            if len(probe_responses) > 1:
                counts["n_multi_response_probes"] += 1
            counts["n_scorable_probes"] += 1
            counts["n_first_response_exact"] += first_correct
            counts["n_any_response_exact"] += any_correct

            serialpos = probe.get("serialpos", "")
            probepos = probe.get("probepos", "")
            subject_trials[subject].append({
                "first_exact": first_correct,
                "any_exact": any_correct,
                "has_response": int(bool(valid_response_words)),
                "multi_response": int(len(probe_responses) > 1),
                "serialpos": serialpos,
                "probepos": probepos,
            })
        counts["n_orphan_response_events"] += max(
            0, len(responses) - matched_response_count
        )

    subjects = sorted(subject_trials)
    if not subjects:
        raise ValueError("no scorable participant probes were found")
    rng = np.random.default_rng(bootstrap_seed)
    summary_rows: list[dict] = []

    def add_summary(group: str, level: str, metric: str, subject_values: dict[str, list[int]]) -> None:
        means = np.asarray([
            float(np.mean(subject_values[subject]))
            for subject in subjects if subject_values.get(subject)
        ], dtype=np.float64)
        if means.size == 0:
            return
        low, high = _bootstrap_mean_ci(
            means, rng=rng, n_bootstrap=n_bootstrap
        )
        summary_rows.append({
            "group": group,
            "level": level,
            "metric": metric,
            "mean_subject_rate": float(means.mean()),
            "ci_low": low,
            "ci_high": high,
            "n_subjects": int(means.size),
            "n_trials": int(sum(len(subject_values[s]) for s in subjects if subject_values.get(s))),
        })

    for metric, field in (
        ("first_response_exact_match", "first_exact"),
        ("any_response_exact_match", "any_exact"),
        ("response_present", "has_response"),
        ("multiple_response_probe", "multi_response"),
    ):
        add_summary(
            "overall", "all", metric,
            {
                subject: [int(row[field]) for row in subject_trials[subject]]
                for subject in subjects
            },
        )

    for group_field, group_name in (("serialpos", "study_serial_position"),
                                    ("probepos", "recall_probe_position")):
        levels = sorted({
            str(row[group_field])
            for subject in subjects for row in subject_trials[subject]
            if row[group_field] not in (None, "", "-999")
        })
        for level in levels:
            for metric, field in (
                ("first_response_exact_match", "first_exact"),
                ("any_response_exact_match", "any_exact"),
            ):
                add_summary(
                    group_name, level, metric,
                    {
                        subject: [
                            int(row[field]) for row in subject_trials[subject]
                            if str(row[group_field]) == level
                        ]
                        for subject in subjects
                    },
                )

    counts["n_subjects"] = len(subjects)
    counts["n_subjects_with_trials"] = len(subjects)
    counts["first_response_exact_rate_trial_weighted"] = (
        counts["n_first_response_exact"] / counts["n_scorable_probes"]
        if counts["n_scorable_probes"] else None
    )
    counts["any_response_exact_rate_trial_weighted"] = (
        counts["n_any_response_exact"] / counts["n_scorable_probes"]
        if counts["n_scorable_probes"] else None
    )
    counts["analysis_unit"] = "participant-level means; bootstrap resamples participants"
    counts["scoring_rule"] = (
        "exact normalized string match between the first/any REC_EVENT response "
        "and the unprobed member of the TEST_PROBE study pair"
    )
    counts["scope"] = (
        "behavioral event fields only; no neural signals or stimulation-condition "
        "variables analyzed; raw words and participant identifiers are not exported"
    )
    return {"counts": [counts], "summaries": summary_rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--download-cache", type=Path, default=Path("external/mm04_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/mm04"))
    args = parser.parse_args()

    if args.dataset_root is not None:
        event_files = list(args.dataset_root.rglob("*_events.tsv"))
    else:
        event_files = _download_event_files(args.download_cache)
    result = analyze_paired_associate_events(event_files)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        path = args.output_dir / f"mm04_{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"event_files={result['counts'][0]['n_event_files']}")
    print(f"subjects={result['counts'][0]['n_subjects']}")
    print(f"probe_trials={result['counts'][0]['n_probe_trials']}")
    print(f"scorable_probes={result['counts'][0]['n_scorable_probes']}")
    print(
        "first_response_exact_rate="
        f"{result['counts'][0]['first_response_exact_rate_trial_weighted']:.6f}"
    )
    print(
        "any_response_exact_rate="
        f"{result['counts'][0]['any_response_exact_rate_trial_weighted']:.6f}"
    )
    for row in result["summaries"]:
        if row["group"] == "overall":
            print(
                "MM04_OVERALL|"
                f"metric={row['metric']}|"
                f"mean_subject_rate={row['mean_subject_rate']:.6f}|"
                f"ci=[{row['ci_low']:.6f},{row['ci_high']:.6f}]|"
                f"n_subjects={row['n_subjects']}"
            )
    for row in result["summaries"]:
        if row["group"] != "overall":
            print(
                "MM04_POSITION|"
                f"group={row['group']}|level={row['level']}|"
                f"metric={row['metric']}|"
                f"mean_subject_rate={row['mean_subject_rate']:.6f}|"
                f"ci=[{row['ci_low']:.6f},{row['ci_high']:.6f}]|"
                f"n_subjects={row['n_subjects']}"
            )
    print(f"metadata={result['counts'][0]}")


if __name__ == "__main__":
    main()
