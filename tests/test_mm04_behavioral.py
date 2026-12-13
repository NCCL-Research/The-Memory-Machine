import csv

from memory_machine.experiments.mm04_behavioral import analyze_paired_associate_events


def _write_events(path, rows):
    fields = [
        "onset", "trial_type", "serialpos", "probepos", "probe_word",
        "resp_word", "study_1", "study_2", "list",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_mm04_scores_first_and_any_response_and_exports_no_identifiers(tmp_path):
    first_subject = tmp_path / "sub-001" / "ses-01" / "events.tsv"
    second_subject = tmp_path / "sub-002" / "ses-01" / "events.tsv"
    _write_events(first_subject, [
        {"onset": "0", "trial_type": "TEST_PROBE", "serialpos": "1",
         "probepos": "1", "probe_word": "apple", "study_1": "apple",
         "study_2": "banana", "list": "1"},
        {"onset": "1", "trial_type": "REC_EVENT", "probepos": "1",
         "resp_word": "orange", "list": "1"},
        {"onset": "2", "trial_type": "REC_EVENT", "probepos": "1",
         "resp_word": "banana", "list": "1"},
        {"onset": "3", "trial_type": "TEST_PROBE", "serialpos": "2",
         "probepos": "2", "probe_word": "dog", "study_1": "cat",
         "study_2": "dog", "list": "1"},
        {"onset": "4", "trial_type": "REC_EVENT", "probepos": "2",
         "resp_word": "<>", "list": "1"},
    ])
    _write_events(second_subject, [
        {"onset": "0", "trial_type": "TEST_PROBE", "serialpos": "1",
         "probepos": "1", "probe_word": "red", "study_1": "red",
         "study_2": "blue", "list": "1"},
        {"onset": "1", "trial_type": "REC_EVENT", "probepos": "1",
         "resp_word": "blue", "list": "1"},
    ])
    result = analyze_paired_associate_events(
        [first_subject, second_subject], n_bootstrap=100
    )
    counts = result["counts"][0]
    assert counts["n_subjects"] == 2
    assert counts["n_scorable_probes"] == 3
    assert counts["n_first_response_exact"] == 1
    assert counts["n_any_response_exact"] == 2
    assert counts["n_missing_response"] == 1
    assert counts["n_multi_response_probes"] == 1
    overall = {row["metric"]: row for row in result["summaries"]
               if row["group"] == "overall"}
    assert overall["first_response_exact_match"]["mean_subject_rate"] == 0.5
    assert overall["any_response_exact_match"]["mean_subject_rate"] == 0.75
    assert all("sub-001" not in str(row) and "sub-002" not in str(row)
               for row in result["summaries"])


def test_mm04_rejects_empty_input():
    import pytest
    with pytest.raises(ValueError):
        analyze_paired_associate_events([])
