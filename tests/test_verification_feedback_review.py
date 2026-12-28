"""Tests for independently rescoring and joining trajectories to the frozen records."""

import math

import pytest

from scripts.verification_feedback import review


def test_per_output_error_uses_training_sd_and_excludes_initial_point():
    y = {"x": [65.0, 65.0, 65.0], "y": [5, 4, 3]}
    z = {"x": [65.0, 85.0, 45.0], "y": [5, 4, 4]}
    assert review.event_error(y, z, {"x": 10, "y": 0.5}) == {"x": 4, "y": 2}
    for changed in ([64, 85, 45], [65, 85], [65, 85, math.nan]):
        with pytest.raises(ValueError):
            review.event_error(y, z | {"x": changed}, {"x": 10, "y": 0.5})
    with pytest.raises(ValueError):
        review.event_error(y, z, {"x": 0, "y": 1})
    with pytest.raises(ValueError):
        review.event_error(y, z, {"y": 1})


def packets():
    q = {"batch": []}
    truth = {"answers": []}
    pred = {}
    scores = {"t": []}
    for event, value in [("e1", 6), ("e2", 7)]:
        s = event + "-slot"
        q["batch"].append(
            {"slot": s, "schedule": {"time": [0, 2], "inputs": {"u": [0, 0]}}}
        )
        truth["answers"].append(
            {"slot": s, "event": event, "targets": {"x": [6, value]}}
        )
        curve = {"fallback": False, "targets": {"x": [6, 6]}, "time": [0, 2]}
        pred[s] = {
            "forecasts": {"t": {"curve": curve, "selected": "x0", "served": "x0"}}
        }
        err = (value - 6) ** 2
        scores["t"].insert(
            0,
            {
                "slot": s,
                "event": event,
                "per_output": {"x": err},
                "raw_nmse": err,
                "nmse": err,
                "fallback": False,
            },
        )
    return q, truth, pred, scores, {"x": 1}, {"t": {}}


def test_validation_events_joined_by_slot_even_when_scores_arrive_in_reverse():
    data = review.valuation(*packets())
    assert [x["event"] for x in data["audit"]["t"]] == ["e1", "e2"]
    assert data["nmse"]["t"] == [{"x": 0}, {"x": 1}]


@pytest.mark.parametrize(
    "problem",
    ["slot", "loss", "target", "fallback", "different", "clock", "missing", "role"],
)
def test_valuation_rejects_mismatch(problem):
    batch = packets()
    q, ans, pred, score, _, _ = batch
    if problem == "slot":
        ans["answers"][0]["slot"] = "e2-slot"
    elif problem == "loss":
        score["t"][0]["nmse"] = 0
    elif problem == "target":
        score["t"][0]["per_output"] = {"y": 1}
    elif problem == "fallback":
        score["t"][0]["fallback"] = True
    elif problem == "different":
        score["t"][0]["event"] = "e9"
    elif problem == "clock":
        q["batch"][0]["schedule"]["time"] = [0, 3]
    elif problem == "missing":
        pred.pop("e1-slot")
    else:
        score["other"] = score["t"]
    with pytest.raises(ValueError):
        review.valuation(*batch)
