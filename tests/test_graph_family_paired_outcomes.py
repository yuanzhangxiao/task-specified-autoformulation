"""Paired differences, order bounds and failure denominators."""

import pytest

from scripts.graph_family import paired_outcomes as panel


def test_shared_and_order_only_relaxation():
    truth = [
        {"low": [0.0, 2.0, 0.0], "high": [1.0, 0.0, 0.0]},
        {"low": [0.0, 0.0, 0.0], "high": [1.0, 3.0, 0.0]},
    ]
    bounds = panel.limits(truth, 1.0)
    assert bounds["order_difference"] == 1.0
    assert bounds["order_nmse"] == 0.25
    assert bounds["shared_difference"] == pytest.approx(2 * 2.5**2 / 4)
    assert bounds["crossings"] == 1
    with pytest.raises(ValueError):
        panel.limits(truth, 0.0)
    with pytest.raises(ValueError):
        panel.limits([{"low": [0.0, 1.0], "high": [0.0, -2.0]}], 1.0)


def test_shared_projection_attained_and_review_preserved():
    truth = [
        {"low": [0.0, 2.0], "high": [1.0, 0.0]},
        {"low": [0.0, 0.0], "high": [1.0, 2.0]},
    ]
    pred = [
        {
            s: {"predicted": [pair[s][0], 1.0], "gap": 0.0, "review": False}
            for s in panel.SIDES
        }
        for pair in truth
    ]
    scores = panel.measure(truth, pred, 2.0)
    assert scores["contrast"] == 1.0
    assert scores["mean"] == 0.25
    assert scores["mean"] == panel.limits(truth, 2.0)["shared_nmse"]
    pred[0]["low"] = {"failure": "integration"}
    report = panel.measure(truth, pred, 2.0)
    assert (
        report["review"] == 1 and report["mean"] is None and report["contrast"] is None
    )
    with pytest.raises(ValueError):
        panel.measure(truth, pred[:-1], 2.0)
