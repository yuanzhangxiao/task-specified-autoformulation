"""An early scientific repair need not stay in the final global band."""

import pytest

from scripts.verification_feedback.prefix import selections, trace
from tests.test_verification_feedback_choices import packet, trial


def test_reselect_all_eligible_candidates_after_each_pair_without_looking_ahead():
    p = packet()
    seq = [trial(0.06), trial(0.09), trial(0.02), trial(0.001, protected=False)]
    choices = {
        f"new-{i // 2:02d}-{i % 2}": row | {"diagnostic": {"calls": 3}}
        for i, row in enumerate(seq)
    }
    rows = selections(p, choices, "new-01-0")
    assert [r["calls"] for r in rows] == [6, 12]
    assert [r["choice"] for r in rows] == ["new-00-0", "new-01-0"]
    assert [r["same_fit_as_final"] for r in rows] == [False, True]
    with pytest.raises(ValueError, match="final selection changed"):
        selections(p, choices, "new-00-0")
    choices.pop("new-01-1")
    with pytest.raises(ValueError, match="Incomplete pair"):
        selections(p, choices, "new-01-0")


def row(i, loss, protected, passes):
    return {
        "slot": f"new-{i // 2:02d}-{i % 2}",
        "graph": str(i // 2),
        "calls": 4,
        "protected": protected,
        "loss": loss,
        "passes": passes,
    }


def test_trace_checks_endpoints_and_distinguishes_decreasing_floor():
    rows = [
        row(0, 1, True, True),
        row(1, 0.05, False, False),
        row(2, 0.5, True, False),
        row(3, 2, True, False),
    ]
    cap = {
        "best_loss": 1,
        "old_minimum": 1.0,
        "parent_ceiling": 1.05,
        "pass": True,
        "competitive": True,
        "fixed_band": True,
        "updated_band": False,
        "union_minimum": 0.5,
    }
    a, b = trace(cap, rows[::-1], set())
    assert a["current_floor"] == 1 and a["updated_band"]
    assert not b["updated_band"] and b["calls"] == 16 and b["competitive"]
    with pytest.raises(ValueError):
        trace(cap, rows[:-1], set())
    with pytest.raises(ValueError):
        trace(cap | {"updated_band": True}, rows, set())
    with pytest.raises(ValueError):
        trace(cap, [rows[0], rows[1] | {"graph": "q"}, *rows[2:]], set())
