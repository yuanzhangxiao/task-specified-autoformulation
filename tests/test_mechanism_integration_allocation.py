"""Finite allocation checks with exact ties and distinct losses."""

from fractions import Fraction

import pytest

from scripts.mechanism_integration import allocation


def row(loss):
    return {
        "events": {"one": float(loss), "two": float(loss)},
        "passed": loss < 5,
        "endorsed": False,
    }


def issue():
    decisions = {
        k: {"trigger": k == "u", "training_loss": 1 if k == "u" else 3} for k in "uvw"
    }
    outcomes = {
        "u": {"stop": row(4), "spend": row(2)},
        "v": {"stop": row(9), "spend": row(3)},
        "w": {"stop": row(2), "spend": row(4)},
    }
    return decisions, outcomes


def test_known_three_allocations():
    x, y = issue()
    p = allocation.assess(x, y)
    assert p["size"] == 3 and p["count"] == 1
    assert p["comparisons"]["relative_to"]["trigger"] == {
        "better": 1,
        "worse": 1,
        "equal": 1,
    }
    s = p["policies"]
    assert (
        s["trigger"]["mean"]
        == s["training_loss"]["mean"]
        == s["uniform"]["mean"]
        == 13 / 3
    )
    assert s["training_loss"]["passed"] == 2.5
    assert s["uniform"]["passed"] == pytest.approx(7 / 3)
    assert s["hindsight"]["mean"] == 3
    assert s["stop"]["mean"] == 5
    assert s["all"]["mean"] == 3
    assert s["training_loss"]["weights"] == {"u": 0, "v": 0.5, "w": 0.5}
    q = allocation.assess(dict(reversed(x.items())), y)
    assert q == p
    limited = allocation.assess(x, y, cap=2)
    assert limited["comparisons"] is None and limited["policies"] == s


@pytest.mark.parametrize("trigger", [False, True])
def test_boundary_budgets_and_rejections(trigger):
    x, y = issue()
    for row_ in x.values():
        row_["trigger"] = trigger
    p = allocation.assess(x, y)
    assert p["size"] == 1 and p["policies"]["trigger"] == p["policies"]["uniform"]
    with pytest.raises(ValueError, match="trigger"):
        allocation.rules({"one": x["u"] | {"validation_loss": 0.1}})
    with pytest.raises(ValueError, match="Missing"):
        allocation.assess(x, {})
    y["u"]["stop"]["events"]["tail"] = 4
    with pytest.raises(ValueError, match="Unpaired"):
        allocation.assess(x, y)
    y["u"]["stop"]["events"]["tail"] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        allocation.assess(x, y)


def test_training_ties_and_bad_counts():
    assert allocation.top({"x": 4, "z": 2, "w": 2, "h": 2}, 2) == {
        "x": 1,
        "h": Fraction(1, 3),
        "w": Fraction(1, 3),
        "z": Fraction(1, 3),
    }
    with pytest.raises(ValueError):
        allocation.top({}, 1)
