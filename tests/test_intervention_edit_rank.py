"""Fitting-only leave-one-intervention-out rankings and conditional gain bounds."""

import numpy as np
import pytest

from autoformalism.research import intervention_edit_rank as rank
from tests.test_witness_memory_product import pulse_case


def projection_case(gains):
    m, rows, term = pulse_case()
    extra = {"inputs": ["v", "v"], "centers": [0.0, 0.0]}
    for r, gain in zip(rows, gains, strict=True):
        x = np.column_stack([r["supplied"][s] for s in m["names"]])
        column = rank.routes.unit_response(
            r["time"], x, m["names"], extra, -0.8, 0.8, "direct"
        )
        r["targets"]["y"] = r["targets"]["y"] + gain * column
    p = rank.product.prepare(m, rows, [], [], driver="v")
    return p, m, term


def run(p, m, term):
    return rank.rank_edits(
        p,
        m,
        -0.8,
        0.8,
        term,
        target_input="v",
        previous_addition={"inputs": ["v", "v"], "route": "direct"},
    )


def test_conditional_leave_event_out_scores_replay_measured_curves():
    problem, model, term = projection_case([0, 1.2, 0, 1.25])
    report = run(problem, model, term)
    assert len(report["candidates"]) == 6
    assert report["isolated_target_events"] == ["train_1"]
    row = next(r for r in report["candidates"] if r["previously_tested"])
    assert row["rank"] == 1
    assert row["eligible"] and row["target_improved"] == 1 and row["all_improved"] == 2
    assert row["all_gain_interval"]["low"] == 0
    assert row["all_gain_interval"]["high"] == pytest.approx(2.4)
    assert not row["all_gain_interval"]["zero_only"]
    for key, gain in [("train_1", 1.25), ("train_3", 1.2)]:
        # The estimated gain equals the other informative event's gain.
        event = problem.events[key]
        measured = row["events"][key]
        assert measured["loo_gain"] == pytest.approx(gain)
        supplied = dict(zip(model["names"], event.signals.T, strict=True))
        base = rank.product.forecast(model, event.time, event.target[0], supplied)
        extra = rank.routes.unit_response(
            event.time, supplied, model["names"], row["term"], -0.8, 0.8, "direct"
        )
        expected = measured["base_nmse"] - np.mean(
            ((event.target - base - gain * extra) / problem.scale) ** 2
        )
        assert measured["decrease"] == pytest.approx(expected)
    assert row["events"]["train_0"]["change"] == "inactive"
    assert row["events"]["train_2"]["change"] == "inactive"
    unrelated = next(
        r for r in report["candidates"] if r["term"]["inputs"] == ["u", "u"]
    )
    assert unrelated["all_informative"] == 2 and not unrelated["eligible"]
    assert unrelated["rank"] is None


def test_conflicting_event_directions_only_share_zero_gain():
    p, m, term = projection_case([0, 1.0, 0, -1.0])
    row = next(r for r in run(p, m, term)["candidates"] if r["previously_tested"])
    assert row["all_gain_interval"] == {"low": 0, "high": 0, "zero_only": True}
    assert row["all_improved"] == 0 and row["mean_decrease"] < 0
    assert row["target_gain_interval"]["high"] == pytest.approx(2.0)
    # A single active event cannot support leave-one-event-out estimation.
    del p.events["train_3"]
    row = next(r for r in run(p, m, term)["candidates"] if r["previously_tested"])
    assert row["reason"] == "fewer_than_two_informative_events" and not row["eligible"]
    assert row["mean_decrease"] is None
    assert row["events"]["train_1"]["change"] == "insufficient_support"


def test_rank_rejects_outside_training_and_inconsistent_rates():
    p, m, term = projection_case([0, 0, 0, 0])
    with pytest.raises(ValueError, match="Feedback"):
        rank.rank_edits(p, m, -0.5, 0.8, term, target_input="v")
    p.events["validation"] = p.events["train_1"]
    with pytest.raises(ValueError, match="training"):
        run(p, m, term)
