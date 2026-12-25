"""The offline exhibit should preserve the evidence and never interpret user text."""

import json

import numpy as np
import pytest

from scripts.fit_allocation import display


def test_display_json_keeps_model_text_inert():
    record = {"name": "</script><p>A & B</p>", "unicode": "λ"}
    result = display.embedded(record)
    assert "<" not in result and "&" not in result and json.loads(result) == record
    with pytest.raises(ValueError):
        display.embedded({"x": float("nan")})


def test_receipt_trace_and_independent_display_extrema():
    zero = {"selection": 1.0}
    x = {
        "D": {"null": zero, "fits": [{"candidate": None}]},
        "L": {"fits": [{"candidate": zero}, {"candidate": {"selection": 0.7}}]},
    }
    assert display.fit_progress(x, "L", [1, -2], 0.7) == [1.0, 1.0, 0.7]
    with pytest.raises(ValueError):
        display.fit_progress(x, "L", [1, -2], 1.0)
    y = np.zeros((1, 20000))
    y[0, 111] = -3.2
    y[0, 155] = 1000
    positions = display.display_indices({"obs": y}, 0)
    assert {0, 111, 155, 19999} <= set(positions) and len(positions) <= 1002


def test_replay_each_live_checkpoint():
    from scripts.fit_allocation import contest, market, profiles
    from tests.test_fit_allocation_contest import scenario

    data, _, ref, plans = scenario()
    archive = profiles.Archive(data, ref["D"], ref["LF617"])
    for q in market.QUESTIONS:
        policy = plans["LF"]["learned"]["policy"]
        policy["next"]["next"]["next"]["ask"] = q
        order = contest.ticket(market.execute(archive, policy))
        checks = display.explain(archive, policy, order)
        assert checks[-1]["question"] == q
        order["order"][0] *= -1
        with pytest.raises(ValueError):
            display.explain(archive, policy, order)
