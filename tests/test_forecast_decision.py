"""Absolute forecast criteria operate on the entire prespecified panel."""

import pytest

from scripts.forecast_decision import summarize


def _record(event="train_one", a=0.0, b=0.2):
    return {
        "event": event,
        "status": "forecast",
        "route": "original",
        "nmse": (a + b) / 2,
        "per_target": {"a": a, "b": b},
        "persistence": {"a": 0.0, "b": 0.0},
    }


def test_absolute_limit_and_target_sensitivity_are_separate():
    row = _record()
    result = summarize([row], True)
    assert result["nmse"] == result["limit"] == 0.1
    assert result["passed"] and not result["per_target_passed"]
    assert result["targets_above_limit"] == ["b"]
    assert result["persistence"] == {"a": 0, "b": 0}
    assert summarize([_record(b=0)], True, limit=0)["passed"]
    easier = row | {"persistence": {"a": 1, "b": 1}}
    assert summarize([easier], True, limit=0.09)["reasons"] == ["mean_nmse_above_limit"]


def test_full_fit_and_coverage_are_independent():
    one = _record() | {"route": "warning"}
    two = _record("train_two", 0, 0)
    result = summarize([two, one], True)
    assert result == summarize([one, two], True)
    assert result["warnings"] == 1
    assert result["nmse"] == 0.05 and result["per_target_passed"]
    assert result["worst_event"] == "train_one"
    absent = summarize([one, two], False)
    assert absent["nmse"] == result["nmse"]
    assert not absent["passed"] and not absent["per_target_passed"]
    assert absent["reasons"] == ["no_all_training_export"]


def test_missing_and_failed_rollouts_cannot_improve_the_verdict():
    ok = _record(b=0)
    failed = {"event": "train_two", "status": "failed", "route": "warning"}
    refusal = {"event": "train_three", "status": "abstained", "route": "abstain"}
    result = summarize([ok, failed, refusal], True)
    assert result["coverage"] == 1 / 3 and result["warnings"] == 0
    assert result["nmse"] is None and result["per_target"] == {}
    assert result["issued"]["nmse"] == 0
    assert result["reasons"] == ["incomplete_coverage"]
    assert not result["passed"] and not result["per_target_passed"]
    assert summarize([refusal], False)["issued"]["nmse"] is None


@pytest.mark.parametrize("limit", [-0.1, float("nan"), float("inf"), True, "0.1"])
def test_reject_invalid_limit(limit):
    with pytest.raises(ValueError):
        summarize([_record()], True, limit=limit)


def test_invalid_records_cannot_disappear_from_panel():
    row = _record()
    for invalid in (
        {"route": "abstain"},
        {"route": "unrecognized"},
        {"status": "abstained"},
        {"status": "failed"},
        {"nmse": 0.01},
        {"event": "test_one"},
        {"persistence": None},
    ):
        with pytest.raises(ValueError):
            summarize([row | invalid], True)
    with pytest.raises(ValueError):
        summarize([row, row], True)
    with pytest.raises(ValueError):
        summarize([], True)
    with pytest.raises(ValueError):
        summarize([row], 1)
