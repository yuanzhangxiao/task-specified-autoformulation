"""The forecast review is outside fitting, including when a fold abstains."""

import json
from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import joint_forecast_score as review
from tests.test_candidate_fitting import _case
from tests.test_integrated_training import _panel_run


@pytest.fixture
def selected(tmp_path, monkeypatch):
    c, spec, train = _case()
    held = train[0] | {"trajectory_id": "train_extra"}
    run = _panel_run(tmp_path, monkeypatch, c, spec, [*train, held])
    root = tmp_path / "fold"
    decision = run(root, calls=90, omit=(held["trajectory_id"],))
    model = sealed_read(root / "model.json")
    assert model["artifact_sha256"] == decision["model"]
    return model, held


def test_forecast_uses_initial_only_and_loss_uses_fitting_scale(selected, monkeypatch):
    model, held = selected
    saved = deepcopy(model)
    original = review.integrated_forecast.predict

    def checked(m, events):
        (signals,) = events
        assert set(signals) == {
            "time",
            "initial",
            "inputs",
            "auxiliaries",
            "covariates",
        }
        assert signals["initial"] == {"y": 3}
        return original(m, events)

    monkeypatch.setattr(review.integrated_forecast, "predict", checked)
    (row,) = review.score_fold(model, [held])
    assert row["status"] == "forecast" and row["nmse"] < 1e-15
    assert review.summarize([row])["passed"]
    scale = model["fit"]["scales"]["y"]
    expected = (1.5**2 + 3**2 + 4**2) / (3 * scale**2)
    assert row["persistence"]["y"] == pytest.approx(expected)
    changed = held | {"targets": {"y": [3, 5.5, 7, 8]}}
    (other,) = review.score_fold(model, [changed])
    assert other["predicted"] == row["predicted"]
    assert other["observed"] != row["observed"]
    assert other["nmse"] == pytest.approx(1 / scale**2)
    assert model == saved and json.loads(json.dumps(row, allow_nan=False)) == row


def test_bad_provenance_refused_before_scoring(selected, monkeypatch):
    model, row = selected

    def forbidden(*args):
        pytest.fail("Bad identity reached prediction")

    monkeypatch.setattr(review.integrated_forecast, "predict", forbidden)
    for bad in ("val_0", "test_0", row["trajectory_id"]):
        with pytest.raises(ValueError, match="unique train"):
            review.score_fold(model, [row, row | {"trajectory_id": bad}])
        with pytest.raises(ValueError, match="unique train"):
            review.summarize(
                [
                    {"event": row["trajectory_id"], "status": "abstained"},
                    {"event": bad, "status": "abstained"},
                ]
            )
    with pytest.raises(ValueError, match="sealed"):
        review.score_fold(model | {"id": "stale"}, [row])


def test_failure_keeps_denominator_and_other_events(selected, monkeypatch):
    model, held = selected
    original = review.integrated_forecast.predict

    def fail_once(m, events):
        if events[0]["initial"]["y"] == 10:
            raise ValueError("Forecast failed replay")
        return original(m, events)

    monkeypatch.setattr(review.integrated_forecast, "predict", fail_once)
    bad = held | {"trajectory_id": "train_bad", "targets": {"y": [10] * 4}}
    rows = review.score_fold(model, [bad, held])
    assert rows[0]["status"] == "failed" and rows[0]["predicted"] is None
    assert rows[0]["nmse"] is None and rows[0]["reason"] == "Forecast failed replay"
    assert rows[1]["status"] == "forecast"
    summary = review.summarize([*rows, {"event": "train_other", "status": "abstained"}])
    assert summary["coverage"] == 1 / 3 and summary["forecasted"] == 1
    assert summary["nmse"] == rows[1]["nmse"]
    assert not summary["passed"] and summary["reasons"] == ["incomplete_coverage"]
    none = review.summarize([rows[0]])
    assert not none["passed"] and none["nmse"] is None and none["worst_event"] is None


def _record(name, a, b):
    return {
        "event": name,
        "status": "forecast",
        "per_target": {"a": a, "b": b},
        "nmse": (a + b) / 2,
        "persistence": {"a": 0.05, "b": 0.25},
    }


def test_equal_event_and_target_weights_and_no_hidden_regression():
    a, b = _record("train_1", 0.1, 0.1), _record("train_2", 0.0, 0.1)
    report = review.summarize([a, b])
    assert report == review.summarize([b, a])
    assert report["passed"] and report["coverage"] == 1
    assert report["nmse"] == pytest.approx(0.075)
    assert report["worst_event"] == a["event"] and report["worst_nmse"] == 0.1
    assert report["per_target"] == {"a": 0.05, "b": 0.1}
    assert not review.summarize([a])["passed"]  # target a regresses
    assert review.summarize([_record("train_1", 0, 0.2)])["passed"]  # exact limit
    assert not review.summarize([_record("train_1", 0, 0.21)])["passed"]
    constant = _record("train_1", 0, 0) | {"persistence": {"a": 0, "b": 0}}
    assert not review.summarize([constant])["passed"]


def test_reject_invalid_results_and_empty_panel():
    good = _record("train_1", 0, 0)
    for bad in (
        {"status": "pending"},
        {"nmse": float("nan")},
        {"nmse": 1},
        {"persistence": {"a": 1}},
        {"per_target": {"a": -1, "b": 1}},
    ):
        with pytest.raises(ValueError):
            review.summarize([good | bad])
    with pytest.raises(ValueError):
        review.summarize([])
