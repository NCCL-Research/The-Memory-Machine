"""MM-05: trial-level behavioural pattern-separation analysis.

Downloads only the public OSF spreadsheets. Participant identifiers are used
transiently to cluster trials and join the published inclusion table; they are
never exported. No imaging or neural-signal files are downloaded or analyzed.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

OSF_NODE = "q9wks"
OSF_VIEW_ONLY_TOKEN = "93849d7075374aad8dfce5b6c69e4e8a"
WORKBOOK_NAMES = {
    "LOC": "miniTRK_APS_Trial-by-Trial_LOC.xlsx",
    "OBJ": "miniTRK_APS_Trial-by-Trial_OBJ.xlsx",
    "SUMMARY": "miniTRK_APS_performance_summary_table.xlsx",
}
STIM_TYPES = ("TARGET", "LURE", "FOIL")


def _normalise_id(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def _to_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _load_workbook_rows(path: Path) -> tuple[list[str], list[dict]]:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    iterator = sheet.iter_rows(values_only=True)
    headers = [str(value).strip() if value is not None else "" for value in next(iterator, ())]
    rows = []
    for values in iterator:
        if not any(value is not None for value in values):
            continue
        rows.append({
            headers[index]: values[index]
            for index in range(min(len(headers), len(values)))
            if headers[index]
        })
    workbook.close()
    return headers, rows


def _urlopen_with_retries(
    request: urllib.request.Request,
    *,
    timeout: float,
    max_attempts: int = 4,
    retry_delay: float = 1.0,
):
    """Open a URL with bounded retries for transient network/server failures.

    OSF occasionally responds with transient 5xx errors. Retrying those responses
    avoids failing a reproducible analysis before the workbook data is available.
    Client errors other than 429 are not retried.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    for attempt in range(max_attempts):
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            retryable = error.code in {429, 500, 502, 503, 504}
            if not retryable or attempt == max_attempts - 1:
                raise
            retry_after = error.headers.get("Retry-After") if error.headers else None
            try:
                delay = float(retry_after) if retry_after is not None else retry_delay * (2 ** attempt)
            except (TypeError, ValueError):
                delay = retry_delay * (2 ** attempt)
            time.sleep(max(0.0, delay))
        except urllib.error.URLError:
            if attempt == max_attempts - 1:
                raise
            time.sleep(max(0.0, retry_delay * (2 ** attempt)))


def download_osf_workbooks(cache_dir: str | Path) -> dict[str, Path]:
    """Download the three behavioural spreadsheets from the public OSF project."""
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    api_url = (
        f"https://api.osf.io/v2/nodes/{OSF_NODE}/files/osfstorage/"
        f"?view_only={OSF_VIEW_ONLY_TOKEN}"
    )
    request = urllib.request.Request(
        api_url,
        headers={
            "User-Agent": "The-Memory-Machine-MM05/1.0",
            "Accept": "application/vnd.api+json",
        },
    )
    with _urlopen_with_retries(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    wanted = set(WORKBOOK_NAMES.values())
    found: dict[str, Path] = {}
    for item in payload.get("data", []):
        name = item.get("attributes", {}).get("name", "")
        if name not in wanted:
            continue
        download_url = item.get("links", {}).get("download")
        if not download_url:
            continue
        request = urllib.request.Request(
            download_url,
            headers={"User-Agent": "The-Memory-Machine-MM05/1.0"},
        )
        with _urlopen_with_retries(request, timeout=120) as response:
            content = response.read()
        path = directory / name
        path.write_bytes(content)
        found[name] = path
    missing = wanted - set(found)
    if missing:
        raise FileNotFoundError(
            "OSF project did not provide required workbooks: " + ", ".join(sorted(missing))
        )
    return {
        task: found[name]
        for task, name in WORKBOOK_NAMES.items()
    }


def _participant_bootstrap(
    values: list[float],
    *,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(array.mean())
    if array.size == 1:
        return mean, mean, mean
    indices = rng.integers(0, array.size, size=(n_bootstrap, array.size))
    samples = array[indices].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return mean, float(low), float(high)


def _corrected_rate(successes: int, total: int) -> float:
    return (successes + 0.5) / (total + 1.0)


def _z(rate: float) -> float:
    return NormalDist().inv_cdf(min(max(rate, 1e-8), 1.0 - 1e-8))


def _dprime_metrics(stim_counts: dict[str, tuple[int, int]]) -> dict[str, float]:
    """Pairwise d' using new-response rates and loglinear correction."""
    new_rates = {
        stim: _corrected_rate(new_count, total)
        for stim, (new_count, total) in stim_counts.items()
        if total > 0
    }
    if set(new_rates) != set(STIM_TYPES):
        return {}
    return {
        # Targets are the old signal; lures/foils are new signals.
        "d_target_vs_lure": _z(new_rates["LURE"]) - _z(new_rates["TARGET"]),
        "d_foil_vs_lure": _z(new_rates["FOIL"]) - _z(new_rates["LURE"]),
        "d_foil_vs_target": _z(new_rates["FOIL"]) - _z(new_rates["TARGET"]),
    }


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_pattern_separation(
    task_rows: dict[str, list[dict]],
    summary_rows: list[dict],
    *,
    bootstrap_seed: int = 20261220,
    n_bootstrap: int = 10_000,
    fit_logistic_models: bool = True,
    fit_cross_validation: bool = False,
) -> dict[str, list[dict]]:
    """Analyze object and location recognition at the participant level."""
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    included = {
        _normalise_id(row.get("Online_ID"))
        for row in summary_rows
        if _normalise_id(row.get("Online_ID"))
    }
    if not included:
        raise ValueError("published performance table contains no participant IDs")
    rng = np.random.default_rng(bootstrap_seed)

    counts_rows: list[dict] = []
    stimtype_rows: list[dict] = []
    dprime_rows: list[dict] = []
    bin_rows: list[dict] = []
    glm_rows: list[dict] = []
    crosscheck_rows: list[dict] = []
    cv_rows: list[dict] = []
    cv_comparison_rows: list[dict] = []

    author_metrics = {
        "OBJ": {
            "d_target_vs_lure": "d_Obj_TL",
            "d_foil_vs_lure": "d_Obj_LF",
            "d_foil_vs_target": "d_Obj_TF",
        },
        "LOC": {
            "d_target_vs_lure": "d_Loc_TL",
            "d_foil_vs_lure": "d_Loc_LF",
            "d_foil_vs_target": "d_Loc_TF",
        },
    }

    for task in ("OBJ", "LOC"):
        rows = task_rows.get(task, [])
        if not rows:
            raise ValueError(f"missing trial-level rows for task {task}")
        participant_ids_all = {
            _normalise_id(row.get("online_ID")) for row in rows
            if _normalise_id(row.get("online_ID"))
        }
        selected = []
        for row in rows:
            participant = _normalise_id(row.get("online_ID"))
            stim = str(row.get("StimType", "")).strip().upper()
            correct = _to_float(row.get("ResponseCorrect"))
            new_response = _to_float(row.get("ResponseNew"))
            if participant not in included or stim not in STIM_TYPES:
                continue
            if correct not in (0.0, 1.0) or new_response not in (0.0, 1.0):
                continue
            selected.append((participant, stim, row, int(correct), int(new_response)))

        participants = sorted({item[0] for item in selected})
        participants_with_rows = participant_ids_all & included
        participants_without_valid_trials = participants_with_rows - set(participants)
        participants_absent_from_workbook = included - participant_ids_all
        if not participants:
            raise ValueError(f"{task} workbook has no valid trials for the published sample")

        participant_stim: dict[str, dict[str, list[tuple[int, int]]]] = {
            participant: {stim: [] for stim in STIM_TYPES}
            for participant in participants
        }
        valid_rows_by_participant: dict[str, list[dict]] = {
            participant: [] for participant in participants
        }
        scoring_matches = 0
        key_matches = 0
        key_compared = 0
        for participant, stim, row, correct, new_response in selected:
            participant_stim[participant][stim].append((correct, new_response))
            valid_rows_by_participant[participant].append(row)
            expected_correct = 1 - new_response if stim == "TARGET" else new_response
            scoring_matches += int(correct == expected_correct)
            key = str(row.get("rec_trial_key.keys", "")).strip().lower()
            if key in ("b", "c"):
                key_compared += 1
                key_matches += int((key == "c") == bool(new_response))

        def _length_counts(values):
            counts = {}
            for value in values:
                counts[len(value)] = counts.get(len(value), 0) + 1
            return ";".join(f"{length}:{count}" for length, count in sorted(counts.items()))

        numeric_ids = all(value.isdigit() for value in included | participant_ids_all)
        padded_intersection = (
            len({value.zfill(6) for value in included}
                & {value.zfill(6) for value in participant_ids_all})
            if numeric_ids else None
        )
        stripped_intersection = (
            len({value.lstrip("0") or "0" for value in included}
                & {value.lstrip("0") or "0" for value in participant_ids_all})
            if numeric_ids else None
        )
        counts_rows.append({
            "task": task,
            "trial_rows_in_workbook": len(rows),
            "participants_in_trial_workbook": len(participant_ids_all),
            "published_final_participants": len(included),
            "final_sample_participants_with_rows": len(participants_with_rows),
            "final_sample_participants_with_valid_trials": len(participants),
            "final_sample_participants_without_valid_trials": len(participants_without_valid_trials),
            "final_sample_participants_absent_from_workbook": len(participants_absent_from_workbook),
            "summary_id_length_counts": _length_counts(included),
            "trial_id_length_counts": _length_counts(participant_ids_all),
            "intersection_after_6_digit_padding": padded_intersection,
            "intersection_after_leading_zero_strip": stripped_intersection,
            "valid_final_sample_trials": len(selected),
            "excluded_or_invalid_trials": len(rows) - len(selected),
            "response_scoring_rule_agreement": scoring_matches / len(selected),
            "response_key_agreement": key_matches / key_compared if key_compared else None,
            "n_key_trials_checked": key_compared,
        })

        per_participant_dprime: dict[str, dict[str, float]] = {}
        per_participant_rates: dict[str, dict[str, dict[str, float]]] = {}
        for participant in participants:
            rates = {}
            stim_counts = {}
            for stim in STIM_TYPES:
                values = participant_stim[participant][stim]
                n = len(values)
                correct_n = sum(pair[0] for pair in values)
                new_n = sum(pair[1] for pair in values)
                rates[stim] = {
                    "n": n,
                    "correct_rate": correct_n / n if n else float("nan"),
                    "new_rate": new_n / n if n else float("nan"),
                    "old_rate": 1.0 - new_n / n if n else float("nan"),
                }
                stim_counts[stim] = (new_n, n)
            per_participant_rates[participant] = rates
            per_participant_dprime[participant] = _dprime_metrics(stim_counts)

        for stim in STIM_TYPES:
            for metric in ("correct_rate", "new_rate", "old_rate"):
                values = [
                    per_participant_rates[p][stim][metric]
                    for p in participants
                    if np.isfinite(per_participant_rates[p][stim][metric])
                ]
                mean, low, high = _participant_bootstrap(
                    values, rng=rng, n_bootstrap=n_bootstrap
                )
                stimtype_rows.append({
                    "task": task,
                    "stim_type": stim,
                    "metric": metric,
                    "mean": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "n_participants": len(values),
                    "n_trials": sum(per_participant_rates[p][stim]["n"] for p in participants),
                })

        for metric in ("d_target_vs_lure", "d_foil_vs_lure", "d_foil_vs_target"):
            values = [
                per_participant_dprime[p][metric]
                for p in participants if metric in per_participant_dprime[p]
            ]
            mean, low, high = _participant_bootstrap(
                values, rng=rng, n_bootstrap=n_bootstrap
            )
            dprime_rows.append({
                "task": task,
                "metric": metric,
                "mean_dprime": mean,
                "ci_low": low,
                "ci_high": high,
                "n_participants": len(values),
            })

            author_col = author_metrics[task][metric]
            author_by_id = {
                _normalise_id(row.get("Online_ID")): _to_float(row.get(author_col))
                for row in summary_rows
                if _normalise_id(row.get("Online_ID"))
            }
            paired = [
                (per_participant_dprime[p][metric], author_by_id[p])
                for p in participants
                if metric in per_participant_dprime[p]
                and author_by_id.get(p) is not None
            ]
            differences = [abs(a - b) for a, b in paired]
            crosscheck_rows.append({
                "task": task,
                "metric": metric,
                "author_summary_column": author_col,
                "n_paired_participants": len(paired),
                "derived_mean": float(np.mean([x[0] for x in paired])) if paired else None,
                "author_mean": float(np.mean([x[1] for x in paired])) if paired else None,
                "author_full_sample_mean": float(np.mean([
                    value for value in author_by_id.values() if value is not None
                ])) if author_by_id else None,
                "mean_absolute_difference": float(np.mean(differences)) if differences else None,
            })

        bin_fields = (
            ("RATING_Enc1_to_Rec_BIN", "RATING_Enc2_to_Rec_BIN")
            if task == "OBJ"
            else ("DIST_Enc1_to_Rec_BIN", "DIST_Enc2_to_Rec_BIN")
        )
        for bin_field in bin_fields:
            per_level: dict[str, dict[str, list[int]]] = {}
            for participant in participants:
                for row in valid_rows_by_participant[participant]:
                    level = row.get(bin_field)
                    if level is None:
                        continue
                    per_level.setdefault(str(level), {}).setdefault(participant, []).append(
                        int(_to_float(row.get("ResponseNew")) or 0)
                    )
            for level in sorted(per_level):
                by_participant = per_level[level]
                values = [
                    float(np.mean(by_participant[p]))
                    for p in sorted(by_participant)
                ]
                mean, low, high = _participant_bootstrap(
                    values, rng=rng, n_bootstrap=n_bootstrap
                )
                bin_rows.append({
                    "task": task,
                    "bin_field": bin_field,
                    "bin_level": level,
                    "mean_new_response_rate": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "n_participants": len(values),
                    "n_trials": sum(len(v) for v in by_participant.values()),
                })

        if fit_cross_validation:
            try:
                from sklearn.dummy import DummyClassifier
                from sklearn.linear_model import LogisticRegression
                from sklearn.metrics import (
                    accuracy_score, balanced_accuracy_score, brier_score_loss,
                    log_loss, roc_auc_score,
                )
                from sklearn.model_selection import GroupKFold
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler

                predictor_fields = (
                    ("RATING_Enc1_to_Rec", "RATING_Enc2_to_Rec")
                    if task == "OBJ"
                    else ("DIST_Enc1_to_Rec", "DIST_Enc2_to_Rec")
                )
                cv_data = []
                for participant, stim, row, correct, new_response in selected:
                    x1 = _to_float(row.get(predictor_fields[0]))
                    x2 = _to_float(row.get(predictor_fields[1]))
                    if x1 is not None and x2 is not None:
                        cv_data.append((participant, new_response, x1, x2))
                if len(cv_data) > 20 and len({item[0] for item in cv_data}) >= 3:
                    groups = np.asarray([item[0] for item in cv_data])
                    y = np.asarray([item[1] for item in cv_data], dtype=np.int64)
                    x1 = np.asarray([item[2] for item in cv_data], dtype=np.float64)
                    x2 = np.asarray([item[3] for item in cv_data], dtype=np.float64)
                    feature_sets = {
                        "intercept_only": np.column_stack([x1]),
                        "enc1_only": x1.reshape(-1, 1),
                        "enc2_only": x2.reshape(-1, 1),
                        "both_main_effects": np.column_stack([x1, x2]),
                        "both_plus_interaction": np.column_stack([x1, x2, x1 * x2]),
                    }
                    n_splits = min(5, len(np.unique(groups)))
                    splitter = GroupKFold(n_splits=n_splits)
                    subject_metrics_by_model = {}
                    for model_name, features in feature_sets.items():
                        predictions = np.full(y.shape, np.nan, dtype=np.float64)
                        for train_idx, test_idx in splitter.split(features, y, groups):
                            if model_name == "intercept_only":
                                model = DummyClassifier(strategy="prior")
                            else:
                                model = make_pipeline(
                                    StandardScaler(),
                                    LogisticRegression(C=1.0, max_iter=2000),
                                )
                            model.fit(features[train_idx], y[train_idx])
                            predictions[test_idx] = model.predict_proba(
                                features[test_idx]
                            )[:, 1]
                        valid = np.isfinite(predictions)
                        y_valid = y[valid]
                        p_valid = predictions[valid]
                        pooled_auc = (
                            float(roc_auc_score(y_valid, p_valid))
                            if len(np.unique(y_valid)) == 2 else float("nan")
                        )
                        subject_metrics = {}
                        for participant in np.unique(groups[valid]):
                            mask = valid & (groups == participant)
                            subject_y = y[mask]
                            subject_p = predictions[mask]
                            if len(subject_y) == 0:
                                continue
                            subject_metrics[participant] = {
                                "auc": (
                                    float(roc_auc_score(subject_y, subject_p))
                                    if len(np.unique(subject_y)) == 2 else float("nan")
                                ),
                                "brier": float(brier_score_loss(subject_y, subject_p)),
                                "log_loss": float(log_loss(subject_y, subject_p, labels=[0, 1])),
                                "accuracy": float(accuracy_score(subject_y, subject_p >= 0.5)),
                                "balanced_accuracy": float(
                                    balanced_accuracy_score(subject_y, subject_p >= 0.5)
                                ),
                            }
                        subject_metrics_by_model[model_name] = subject_metrics
                        row = {
                            "task": task,
                            "model": model_name,
                            "cv_scheme": f"{n_splits}-fold GroupKFold by participant",
                            "n_trials": int(valid.sum()),
                            "n_participants": int(len(subject_metrics)),
                            "pooled_auc_supplementary": pooled_auc,
                        }
                        for metric in ("auc", "brier", "log_loss", "accuracy", "balanced_accuracy"):
                            values = [
                                metrics[metric]
                                for metrics in subject_metrics.values()
                                if np.isfinite(metrics[metric])
                            ]
                            mean, low, high = _participant_bootstrap(
                                values, rng=rng, n_bootstrap=n_bootstrap
                            )
                            row[f"mean_subject_{metric}"] = mean
                            row[f"subject_{metric}_ci_low"] = low
                            row[f"subject_{metric}_ci_high"] = high
                        cv_rows.append(row)

                    reference = subject_metrics_by_model.get("both_main_effects", {})
                    for comparator in ("enc1_only", "enc2_only", "both_plus_interaction"):
                        comparison = subject_metrics_by_model.get(comparator, {})
                        paired_subjects = sorted(set(reference) & set(comparison))
                        for metric in ("auc", "brier", "log_loss"):
                            differences = [
                                reference[participant][metric] - comparison[participant][metric]
                                for participant in paired_subjects
                                if np.isfinite(reference[participant][metric])
                                and np.isfinite(comparison[participant][metric])
                            ]
                            mean, low, high = _participant_bootstrap(
                                differences, rng=rng, n_bootstrap=n_bootstrap
                            )
                            cv_comparison_rows.append({
                                "task": task,
                                "reference_model": "both_main_effects",
                                "comparator_model": comparator,
                                "metric": metric,
                                "delta_reference_minus_comparator": mean,
                                "ci_low": low,
                                "ci_high": high,
                                "n_paired_participants": len(differences),
                                "interpretation": (
                                    "positive favors both_main_effects for AUC; "
                                    "negative favors both_main_effects for Brier/log_loss"
                                ),
                            })
            except Exception as error:
                cv_rows.append({
                    "task": task,
                    "model": "MODEL_ERROR",
                    "error_type": type(error).__name__,
                    "cv_scheme": "GroupKFold by participant",
                })

        if fit_logistic_models:
            try:
                import pandas as pd
                import statsmodels.api as sm

                predictor_fields = (
                    ("RATING_Enc1_to_Rec", "RATING_Enc2_to_Rec")
                    if task == "OBJ"
                    else ("DIST_Enc1_to_Rec", "DIST_Enc2_to_Rec")
                )
                glm_data = []
                for participant, stim, row, correct, new_response in selected:
                    x1 = _to_float(row.get(predictor_fields[0]))
                    x2 = _to_float(row.get(predictor_fields[1]))
                    if x1 is None or x2 is None:
                        continue
                    glm_data.append((participant, new_response, x1, x2))
                if len(glm_data) > 20 and len({x[0] for x in glm_data}) > 2:
                    frame = pd.DataFrame(
                        glm_data, columns=["participant", "new_response", "x1", "x2"]
                    )
                    frame["x1_z"] = (
                        frame["x1"] - frame["x1"].mean()
                    ) / (frame["x1"].std(ddof=0) or 1.0)
                    frame["x2_z"] = (
                        frame["x2"] - frame["x2"].mean()
                    ) / (frame["x2"].std(ddof=0) or 1.0)
                    frame["interaction"] = frame["x1_z"] * frame["x2_z"]
                    design = sm.add_constant(frame[["x1_z", "x2_z", "interaction"]])
                    fitted = sm.GLM(
                        frame["new_response"],
                        design,
                        family=sm.families.Binomial(),
                    ).fit(
                        cov_type="cluster",
                        cov_kwds={"groups": frame["participant"]},
                    )
                    ci = fitted.conf_int()
                    for term in fitted.params.index:
                        beta = float(fitted.params[term])
                        se = float(fitted.bse[term])
                        glm_rows.append({
                            "task": task,
                            "predictor": term,
                            "beta": beta,
                            "cluster_robust_se": se,
                            "z_value": float(fitted.tvalues[term]),
                            "p_value": float(fitted.pvalues[term]),
                            "odds_ratio": float(np.exp(beta)),
                            "ci_low_beta": float(ci.loc[term, 0]),
                            "ci_high_beta": float(ci.loc[term, 1]),
                            "n_trials": int(len(frame)),
                            "n_participants": int(frame["participant"].nunique()),
                            "model": "binomial GLM with participant-clustered robust standard errors",
                        })
            except Exception as error:
                glm_rows.append({
                    "task": task,
                    "predictor": "MODEL_ERROR",
                    "error_type": type(error).__name__,
                    "model": "binomial GLM with participant-clustered robust standard errors",
                })

    metadata_rows = [{
        "study": "MM-05",
        "dataset": "Item and Spatial Pattern Separation of Non-meaningful Fractal Images",
        "source": "OSF project q9wks; public trial-by-trial object and location workbooks",
        "final_sample_rule": "join trial-level rows to the 39 participant IDs in the published performance summary table",
        "primary_outcome": "binary ResponseNew (1=new, 0=old)",
        "dprime_rule": "loglinear-corrected pairwise signal-detection d-prime",
        "inference_unit": "participant",
        "glm_scope": "exploratory binomial GLM with participant-clustered robust standard errors; not a random-intercept GLMM",
        "privacy": "participant identifiers and raw stimulus data are never exported",
        "neural_scope": "behavioral spreadsheets only; no fMRI or neural-signal analysis",
    }]
    return {
        "counts": counts_rows,
        "stimtype": stimtype_rows,
        "dprime": dprime_rows,
        "similarity_bins": bin_rows,
        "glm": glm_rows,
        "author_crosscheck": crosscheck_rows,
        "cross_validation": cv_rows,
        "cross_validation_comparisons": cv_comparison_rows,
        "metadata": metadata_rows,
    }


def run_mm05(
    *,
    cache_dir: str | Path = "external/mm05_osf",
    output_dir: str | Path = "artifacts/mm05",
    n_bootstrap: int = 10_000,
    fit_logistic_models: bool = True,
    fit_cross_validation: bool = True,
) -> dict[str, list[dict]]:
    paths = download_osf_workbooks(cache_dir)
    task_rows = {}
    for task in ("OBJ", "LOC"):
        _, task_rows[task] = _load_workbook_rows(paths[task])
    _, summary_rows = _load_workbook_rows(paths["SUMMARY"])
    result = analyze_pattern_separation(
        task_rows,
        summary_rows,
        n_bootstrap=n_bootstrap,
        fit_logistic_models=fit_logistic_models,
        fit_cross_validation=fit_cross_validation,
    )
    directory = Path(output_dir)
    for name, rows in result.items():
        _write_rows(directory / f"mm05_{name}.csv", rows)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path("external/mm05_osf"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/mm05"))
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--skip-glm", action="store_true")
    args = parser.parse_args()
    result = run_mm05(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        n_bootstrap=args.bootstrap,
        fit_logistic_models=not args.skip_glm,
    )
    for row in result["counts"]:
        print(f"MM05_COUNTS|{row}")
    for row in result["dprime"]:
        print(
            "MM05_DPRIME|"
            f"task={row['task']}|metric={row['metric']}|"
            f"mean={row['mean_dprime']:.6f}|"
            f"ci=[{row['ci_low']:.6f},{row['ci_high']:.6f}]|"
            f"n={row['n_participants']}"
        )
    for row in result["similarity_bins"]:
        print(
            "MM05_BIN|"
            f"task={row['task']}|field={row['bin_field']}|"
            f"level={row['bin_level']}|"
            f"new_rate={row['mean_new_response_rate']:.6f}|"
            f"ci=[{row['ci_low']:.6f},{row['ci_high']:.6f}]"
        )
    for row in result["cross_validation"]:
        if row.get("model") != "MODEL_ERROR":
            print(
                "MM05_CV|"
                f"task={row['task']}|model={row['model']}|"
                f"mean_subject_auc={row['mean_subject_auc']:.6f}|"
                f"subject_auc_ci=[{row['subject_auc_ci_low']:.6f},{row['subject_auc_ci_high']:.6f}]|"
                f"mean_subject_log_loss={row['mean_subject_log_loss']:.6f}|"
                f"mean_subject_brier={row['mean_subject_brier']:.6f}"
            )
        else:
            print(f"MM05_CV_ERROR|task={row['task']}|error={row['error_type']}")
    for row in result["cross_validation_comparisons"]:
        print(
            "MM05_CV_COMPARE|"
            f"task={row['task']}|reference={row['reference_model']}|"
            f"comparator={row['comparator_model']}|metric={row['metric']}|"
            f"delta={row['delta_reference_minus_comparator']:.6f}|"
            f"ci=[{row['ci_low']:.6f},{row['ci_high']:.6f}]|"
            f"n={row['n_paired_participants']}"
        )
    for row in result["glm"]:
        if row.get("predictor") != "MODEL_ERROR":
            print(
                "MM05_GLM|"
                f"task={row['task']}|predictor={row['predictor']}|"
                f"beta={row['beta']:.6f}|"
                f"se={row['cluster_robust_se']:.6f}|"
                f"p={row['p_value']:.6g}"
            )
        else:
            print(f"MM05_GLM_ERROR|task={row['task']}|error={row['error_type']}")
    for row in result["author_crosscheck"]:
        print(f"MM05_CROSSCHECK|{row}")


if __name__ == "__main__":
    main()
