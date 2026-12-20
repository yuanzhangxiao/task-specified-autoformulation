"""Check that the independent readout, cost measurement and report fail closed."""

import csv
import io
import json

import pytest

from scripts.forecast_all import ablate, audit, effort, report, score


def test_independent_scores_check_raw_and_normalized_errors():
    obs = {"x": [10, 1, 3]}
    forecast = {"x": [17, 2, 2]}
    scales = {"x": 2}
    expected = {"rmse": {"x": 1}, "per_target": {"x": 0.25}, "nmse": 0.25}
    assert audit._check_metric(expected, obs, forecast, scales) == 0
    with pytest.raises(ValueError, match="raw RMSE"):
        audit._check_metric(expected, obs, {"x": [0, 0, 0]}, scales)
    with pytest.raises(ValueError, match="target NMSE"):
        audit._check_metric(expected, obs, forecast, {"x": 1})
    with pytest.raises(ValueError, match="event NMSE"):
        audit._check_metric(expected | {"nmse": 1.5}, obs, forecast, scales)
    with pytest.raises(ValueError, match="Zero scale"):
        audit._check_metric(expected, obs, forecast, {"x": 0})
    unknown = expected | {"nmse": None, "per_target": {"x": None}}
    assert audit._check_metric(unknown, obs, forecast, {"x": 0}) == 0


def test_timing_rejects_changed_warnings(monkeypatch):
    saved = {"recommendation": "id", "forecasts": [{"method": "a", "warnings": []}]}
    monkeypatch.setattr(effort.issue, "context", lambda *args: None)
    monkeypatch.setattr(
        effort.issue, "forecast", lambda *args: {"method": "a", "warnings": ["other"]}
    )
    with pytest.raises(ValueError, match="Replay"):
        effort._measure(None, None, {"event": {}}, saved)


def test_review_displays_literal_text_without_execution():
    text = "</script><script>throw Error()</script>&"
    result = report._render({"target": text})
    assert text not in result
    payload = result.split('id="payload">')[1].split("</script>")[0]
    assert json.loads(payload) == {"target": text}
    table = report._csv([{"name": " \t=1+1", "error": -1.5}])
    assert list(csv.DictReader(io.StringIO(table))) == [
        {"name": "' \t=1+1", "error": "-1.5"}
    ]


def test_common_cohort_enables_worse_forecasts_and_tracks_failures():
    def event(group, actual, **options):
        return {
            "packet": group,
            "source": actual,
            "scores": {
                k: {"status": "forecast" if v is not None else "failed", "nmse": v}
                for k, v in (
                    {"persistence": 1.0, "response_reference": 0.2} | options
                ).items()
            },
        }

    records = [
        event(
            "a", "original", original=0.8, protected_revision=None, joint_revision=0.1
        ),
        event("a", "saved_fit", saved_fit=0.3),
        event("b", "additional_fit", additional_fit=0.0),
    ]
    rows = ablate.comparison(records)
    assert rows[2]["worse"] == 1 and rows[3]["changed"] == 0
    assert rows[4]["worse"] == 1 and rows[6]["better"] == 1
    assert rows[6]["mean"] == pytest.approx(1.1 / 3)
    assert rows[6]["mean_by_packet"] == pytest.approx(1.1 / 4)
    assert rows[6]["after_changed"] == 0.0
    assert all(r["scored"] == 3 for r in rows)
    assert sum(r["delta"] for r in rows) == pytest.approx(
        rows[-1]["mean"] - rows[0]["mean"]
    )
    records[0]["source"] = "joint_revision"
    with pytest.raises(ValueError, match="issued forecast"):
        ablate.comparison(records)


def test_missing_normalization_is_never_a_reason_to_change_prediction():
    a = {
        "packet": "a",
        "source": "protected_revision",
        "scores": {
            "persistence": {"status": "forecast", "nmse": 1.0},
            "protected_revision": {"status": "undefined_normalization", "nmse": None},
        },
    }
    assert ablate.comparison([a])[-1]["scored"] == 0
    with pytest.raises(ValueError, match="attempt ledger"):
        ablate.routes({"persistence": "failed"})


def test_flat_fitting_target_still_keeps_forecast_and_raw_error():
    train = [{"targets": {"y": [0.1] * 17}} for _ in range(5)]
    obs = {"trajectory_id": "train_005", "targets": {"y": [0.1, 0.2]}}
    pred = {"y": [0.1, 0.1]}
    scales = score._scales(train)
    assert scales == {"y": 0} and audit._scale([0.1] * 85) == 0.0
    shot = {"status": "forecast", "predicted": pred, "warnings": []}
    issued = {
        "method": "response_reference",
        "attempts": {"persistence": shot, "response_reference": shot},
        "support": {"unvaried_in_training": []},
        "fallback_after_failure": False,
        "unassessed_domains": ["y"],
    }
    fit = {
        "original_route": "abstain",
        "continuation": {"cause": "unknown"},
        "scientific_review": {"assessment": "unknown"},
        "graph_repair": None,
    }
    for i, r in enumerate(train):
        r["trajectory_id"] = f"train_{i:03}"
    fold = score._fold(
        "p", "k", [*train, obs], [obs["trajectory_id"]], {"forecasts": [issued]}, fit
    )
    summary = score.aggregate(fold["events"], fold["details"], [])
    rec = fold["events"][0]["scores"]["response_reference"]
    assert rec["status"] == "undefined_normalization" and rec["rmse"]["y"] == 0.1
    assert audit._check_metric(rec, obs["targets"], pred, scales) == 0.0
    assert summary["groups"]["all"]["primary"]["missing"] == 1
    assert summary["methods"] == {"response_reference": 1}
    assert summary["unassessed_domains"] == 1
    assert summary["domain_or_grid_warnings"] == 0
    assert summary["ablation"][-1]["sources"] == {"response_reference": 1}


def test_audit_preserves_an_attempted_failure_instead_of_counting_an_abstention():
    previous = {"status": "failed", "reason": "domain"}
    record = {
        "methods": {"joint": "joint_revision"},
        "scores": {"joint_revision": previous},
        "nmse": {"joint": None},
    }
    attempts = {"joint_revision": previous}
    assert audit._unissued("joint", previous, record, attempts) == "failed"
    absent = {"status": "abstained"}
    assert audit._unissued("unused", absent, record, attempts) == "abstained"
    with pytest.raises(ValueError, match="Changed earlier"):
        audit._unissued("joint", absent, record, attempts)
    with pytest.raises(ValueError, match="Changed earlier"):
        audit._unissued("joint", previous | {"reason": "other"}, record, attempts)
    with pytest.raises(ValueError, match="Changed earlier"):
        audit._unissued(
            "joint", previous, record, {"joint_revision": {"status": "forecast"}}
        )
