from memory_machine.experiments.mm05_pattern_separation import analyze_pattern_separation


def _synthetic_rows(task):
    rows = []
    for participant in (101, 102):
        for stim, responses in {
            "TARGET": (0, 0, 0, 1),
            "LURE": (0, 1, 1, 1),
            "FOIL": (1, 1, 1, 1),
        }.items():
            for index, new_response in enumerate(responses):
                correct = 1 - new_response if stim == "TARGET" else new_response
                row = {
                    "online_ID": participant,
                    "StimType": stim,
                    "ResponseNew": new_response,
                    "ResponseCorrect": correct,
                    "rec_trial_key.keys": "c" if new_response else "b",
                    "RATING_Enc1_to_Rec_BIN": (
                        "target" if stim == "TARGET" else
                        "foil" if stim == "FOIL" else
                        ("low", "medium", "high", "high")[index]
                    ),
                    "RATING_Enc2_to_Rec_BIN": (
                        "target" if stim == "TARGET" else
                        "foil" if stim == "FOIL" else
                        ("low", "medium", "high", "high")[index]
                    ),
                    "DIST_Enc1_to_Rec_BIN": (
                        0 if stim == "TARGET" else 4 if stim == "FOIL" else index + 1
                    ),
                    "DIST_Enc2_to_Rec_BIN": (
                        0 if stim == "TARGET" else 4 if stim == "FOIL" else index + 1
                    ),
                    "RATING_Enc1_to_Rec": float(index + 1),
                    "RATING_Enc2_to_Rec": float(index + 2),
                    "DIST_Enc1_to_Rec": float((index + 1) * 100),
                    "DIST_Enc2_to_Rec": float((index + 2) * 100),
                    "Task": task,
                    "TrialType": task,
                }
                rows.append(row)
    return rows


def test_mm05_uses_published_final_sample_and_validates_scoring():
    task_rows = {
        "OBJ": _synthetic_rows("OBJ"),
        "LOC": _synthetic_rows("LOC"),
    }
    summary_rows = [
        {
            "Online_ID": participant,
            "d_Obj_TL": 0.5, "d_Obj_LF": 0.5, "d_Obj_TF": 1.0,
            "d_Loc_TL": 0.5, "d_Loc_LF": 0.5, "d_Loc_TF": 1.0,
        }
        for participant in (101, 102)
    ]
    result = analyze_pattern_separation(
        task_rows, summary_rows, n_bootstrap=100, fit_logistic_models=False
    )
    assert len(result["counts"]) == 2
    assert all(row["published_final_participants"] == 2 for row in result["counts"])
    assert all(row["response_scoring_rule_agreement"] == 1.0 for row in result["counts"])
    assert all(row["response_key_agreement"] == 1.0 for row in result["counts"])
    assert len(result["dprime"]) == 6
    assert len(result["author_crosscheck"]) == 6
    assert all(row["n_participants"] == 2 for row in result["dprime"])
    assert all("online_ID" not in row and "MR_ID" not in row
               for group in result.values() for row in group)


def test_mm05_pairwise_dprime_ordering_reflects_new_response_rates():
    task_rows = {
        "OBJ": _synthetic_rows("OBJ"),
        "LOC": _synthetic_rows("LOC"),
    }
    summary_rows = [
        {
            "Online_ID": participant,
            "d_Obj_TL": 0.5, "d_Obj_LF": 0.5, "d_Obj_TF": 1.0,
            "d_Loc_TL": 0.5, "d_Loc_LF": 0.5, "d_Loc_TF": 1.0,
        }
        for participant in (101, 102)
    ]
    result = analyze_pattern_separation(
        task_rows, summary_rows, n_bootstrap=100, fit_logistic_models=False
    )
    obj = {row["metric"]: row["mean_dprime"] for row in result["dprime"] if row["task"] == "OBJ"}
    assert obj["d_target_vs_lure"] > 0
    assert obj["d_foil_vs_lure"] > 0
    assert obj["d_foil_vs_target"] > obj["d_target_vs_lure"]


def test_osf_request_retries_transient_server_error(monkeypatch):
    import urllib.error
    import urllib.request

    from memory_machine.experiments.mm05_pattern_separation import _urlopen_with_retries

    calls = []
    sleeps = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout):
        calls.append((request.full_url, timeout))
        if len(calls) == 1:
            raise urllib.error.HTTPError(
                request.full_url, 500, "server error", {}, None
            )
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        "memory_machine.experiments.mm05_pattern_separation.time.sleep",
        sleeps.append,
    )
    request = urllib.request.Request("https://osf.io/example")
    with _urlopen_with_retries(request, timeout=30) as response:
        assert isinstance(response, Response)

    assert len(calls) == 2
    assert sleeps == [1.0]


def test_osf_request_stops_after_bounded_transient_failures(monkeypatch):
    import urllib.error
    import urllib.request

    from memory_machine.experiments.mm05_pattern_separation import _urlopen_with_retries

    calls = []
    sleeps = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url, 500, "server error", {}, None
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        "memory_machine.experiments.mm05_pattern_separation.time.sleep",
        sleeps.append,
    )
    request = urllib.request.Request("https://osf.io/example")

    import pytest
    with pytest.raises(urllib.error.HTTPError):
        _urlopen_with_retries(request, timeout=30, max_attempts=4)

    assert len(calls) == 4
    assert sleeps == [1.0, 2.0, 4.0]


def test_osf_request_does_not_retry_non_transient_client_error(monkeypatch):
    import urllib.error
    import urllib.request

    from memory_machine.experiments.mm05_pattern_separation import _urlopen_with_retries

    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url, 404, "not found", {}, None
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    request = urllib.request.Request("https://osf.io/example")

    import pytest
    with pytest.raises(urllib.error.HTTPError):
        _urlopen_with_retries(request, timeout=30)

    assert len(calls) == 1
