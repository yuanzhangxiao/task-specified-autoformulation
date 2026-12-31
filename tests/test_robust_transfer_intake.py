"""The pre-fit screen never grants the first slot a hindsight incumbent."""

from dataclasses import replace

import pytest

from scripts.robust_transfer import intake
from tests.test_robust_transfer_models import observed, one


def cost(stamp, loss, *, support=False, fail=False):
    return {
        "loss": loss,
        "stamp": stamp,
        "calls": 7,
        "issues": ["failed"] if fail else [],
        "assessment": "supported" if support else "unknown",
    }


def test_immutable_pre_fit_floor_does_not_depend_on_seeds_or_labels():
    t = one().data
    case = {"model": observed(), "start": 1}
    slots = {
        "a": case,
        "b": case | {"label": "X"},
        "c": case | {"start": 2},
        "d": {"readout": {}},
    }
    result = intake.project(t, "test", slots)
    assert result["a"] == result["b"] != result["c"]
    assert result["a"]["targets"] == result["c"]["targets"]
    assert result["a"]["targets"]["y1"] > 0
    assert result["d"]["targets"] is None
    with pytest.raises(ValueError, match="Ambiguous"):
        intake.project(t, "test", {"a": case | {"readout": {}}})
    with pytest.raises(ValueError, match="Unsupported"):
        intake.project(replace(t, noisy=True), "test", slots)


def test_nominal_order_preserves_prior_and_duplicate_cost_charging():
    costs = {
        "a": cost("x", 0.3),
        "b": cost("y", 0.2),
        "c": cost("x", 0.3),
        "d": cost("d", None, fail=True),
        "e": cost("e", 0.19, support=True),
        "f": cost("f", 0.4),
    }
    floors = {"a": 0.25, "b": None, "c": 0.25, "d": 0.3, "e": 0.17, "f": 0.21}
    projected = {
        k: {"stamp": costs[k]["stamp"], "targets": None if v is None else {"y1": v}}
        for k, v in floors.items()
    }
    trace, counts = intake.account(dict(reversed(projected.items())), costs)
    assert [k for k, r in trace.items() if r.get("dominated")] == ["c", "d", "f"]
    assert [k for k, r in trace.items() if r.get("dominated_supported")] == ["f"]
    assert trace["a"]["prior"] is None and trace["e"]["prior"] == 0.2
    assert counts["dominated"] == 3 and counts["dominated_unique"] == 2
    assert counts["dominated_calls"] == 14
    assert counts["dominated_qualified"] == 2 and counts["qualified"] == 5
    assert counts["ode_calls"] == 28 and counts["calls"] == 35
    assert counts["charged"] == 6 and counts["readout"] == 1
    with pytest.raises(ValueError, match="identity"):
        intake.account(projected, costs | {"c": cost("x", 0.4)})


def test_incumbent_tolerance_is_two_sided_and_replay_rejects_impossible_loss():
    assert not intake.above(0.11, None)
    assert not intake.above(1e-11, 0.0)
    assert not intake.above(10.0 + 9e-10, 10.0)
    assert intake.above(1.1e-11, 0)
    r = {"a": {"targets": {"y1": 0.03, "y2": 0.01}, "stamp": "x"}}
    with pytest.raises(ValueError, match="below"):
        intake.account(r, {"a": cost("x", 0.035)})
    with pytest.raises(ValueError, match="identity"):
        intake.account(r, {"a": cost("y", 0.04)})
    with pytest.raises(ValueError, match="qualified"):
        intake.account(r, {"a": cost("x", None)})
    with pytest.raises(ValueError, match="Different"):
        intake.account(r, {})
