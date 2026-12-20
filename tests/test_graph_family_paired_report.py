"""Reversal evidence and additional fits stay attached to the right controls."""

from __future__ import annotations

import pytest

from scripts.graph_family import paired_outcomes, paired_report


def test_complete_pairing_and_tiny_numerical_changes():
    truth = [
        {"low": [0, 2.0], "high": [1.0, 1.0]},
        {"low": [0.0, 1.0 + 1e-12], "high": [1.0, 1.0]},
    ]
    pred = [
        {
            s: {"predicted": [v[0], 1.0], "review": False, "gap": 0}
            for s, v in pair.items()
        }
        for pair in truth
    ]
    scores = {
        "target": truth,
        "norm": 2.0,
        "limits": paired_outcomes.limits(truth, 2.0),
        "decisions": {"complete": "original"},
        "results": {"original": paired_outcomes.measure(truth, pred, 2.0)},
    }
    test = paired_report.checked_pairs(scores, {"original": pred}, 2.0)
    assert test["summary"]["observed"]["reversals"] == 1
    assert test["summary"]["original"]["reversals"] == 0
    assert test["pairs"][0]["peaks"]["observed"] == 0.5
    assert test["summary"]["original"]["contrast"] == pytest.approx(0.125)
    for r in test["pairs"]:
        r["shape"] = "shape"
    case = {
        "choices": {"triggered": "original"},
        "prospective": test,
        "tolerance": 0.001,
    }
    assert (
        len(paired_report.csv_records({"trial": case, "other": {"prospective": None}}))
        == 2
    )
    with pytest.raises(ValueError, match="incomplete"):
        paired_report.checked_pairs(scores, {}, 2.0)
    with pytest.raises(ValueError, match="scale"):
        paired_report.checked_pairs(scores, {"original": pred}, 1.0)
    pred[0]["low"]["predicted"][1] = 4.0
    with pytest.raises(ValueError, match="score"):
        paired_report.checked_pairs(scores, {"original": pred}, 2.0)


def test_plot_shared_history_only_and_exclude_unverified_control():
    rows = [
        {
            "trajectory_id": k,
            "inputs": {"u": [0.0, 1.0, x]},
            "targets": {"y": vals},
            "time": [0.0, 1.0, 2.0],
        }
        for k, x, vals in [("first", 0.1, [0, 3, 9]), ("second", 0.4, [2, 2, 0])]
    ]
    curves = {v["trajectory_id"]: {"predicted": v["targets"]["y"]} for v in rows}
    decision = {
        "observation": {
            "reversals": [
                {"sample": 1, "time": 1.0, "high": "second", "low": "first", "gap": 1.0}
            ]
        },
        "trials": {"trial": {"result": {"curves": curves}}},
        "choices": {"feedback": "trial", "complete": "trial"},
    }
    points = {"trial": {"qualified": False, "replay": {"curves": curves}}}
    item = paired_report.overlaps(rows, decision, points)[0]
    assert item["time"] == [0.0, 1.0]
    assert item["differences"]["observed"] == [-2, 1]
    assert "constrained" not in item["differences"]
    points["trial"]["qualified"] = True
    assert paired_report.overlaps(rows, decision, points)[0]["differences"][
        "constrained"
    ] == [-2, 1]
    rows[0]["inputs"]["u"][1] = 1.01
    with pytest.raises(ValueError, match="shared input"):
        paired_report.overlaps(rows, decision, points)


def test_after_input_excludes_the_shared_lead_in():
    time = [0.0, 1.0, 2.0, 3.0]
    y = {"observed": [-2.0, 1.0, 2.0, 4.0], "original": [-2.0, 1e5, 2.0, 0.0]}
    q = {"observed": [0.0] * 4, "original": [0.0] * 4}
    row = {
        "input": [1.0, 1.0, 0.0, 0.0],
        "levels": {"low": y, "high": q},
        "curves": {"observed": y["observed"]},
        "loss": {"original": {}},
    }
    post = paired_report.after_input(row, time, 2.0)
    assert post["crossed_before_change"] is True
    assert post["first_changed_knot"] == 2.0
    assert post["nmse"]["original"] == pytest.approx(1.0)
    row["input"] = [1.0] * 4
    assert paired_report.after_input(row, time, 2.0) == {}
    with pytest.raises(ValueError, match="finite input"):
        paired_report.after_input(row, time[:-1], 2.0)
