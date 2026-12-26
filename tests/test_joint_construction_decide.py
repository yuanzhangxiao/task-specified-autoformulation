"""A scientific abstention retains a measurable numerical prediction."""

import pytest

from scripts.hypothesis_selection.policy import Candidate
from scripts.joint_construction.decide import groups, select


def row(key, loss, status="consistent", cost=1):
    check = {
        "kind": "positive_loop",
        "status": status,
        "source": "a",
        "target": "a",
        "veto": False,
    }
    return Candidate(key, loss, (cost,), key, (check,), ())


def test_no_switch_among_incomplete_models():
    pool = [row("fast", 0.1, "conflict"), row("slow", 0.7, "unresolved")]
    x = select(pool, True)
    assert x["primary"] == x["reference"]
    assert x["primary"]["key"] == "fast"
    assert x["scientific"] is None
    assert set(x["frontier"]) == {"fast", "slow"}


def test_report_both_outside_band_instead_of_sacrificing_numerical_accuracy():
    pool = [row("fast", 0.1, "conflict"), row("slow", 0.106)]
    x = select(pool, True)
    assert x["decision"] == "supported_outside_band"
    assert x["primary"]["key"] == "fast"
    assert x["scientific"]["key"] == "slow"
    assert not x["primary"]["supported"]


def test_science_can_break_ties_only_when_covered():
    pool = [row("parent", 0.1, "unresolved"), row("child", 0.105)]
    x = select(pool, True)
    assert x["primary"] == x["scientific"]
    assert x["primary"]["key"] == "child"
    assert x["reference"]["key"] == "parent"
    x = select(pool, False)
    assert x["supported"] == ["child"]
    assert x["scientific"] is None and x["primary"] == x["reference"]


def test_additive_recovery_preserves_earlier_supported_vectors():
    rosters = {"H": ["old"], "J": ["new"]}
    models = {
        c.key: c
        for c in [row("old", 0.2), row("old+", 0.15, "conflict"), row("new+", 0.1)]
    }
    z = groups(rosters, models, True)
    assert z["H+"]["scientific"]["key"] == "old"
    assert z["J"]["primary"]["key"] == "numerical_only"
    assert z["HJ+"]["primary"]["key"] == "new+"
    assert z["HJ"]["primary"]["key"] == "old"
    assert z["J+"]["qualified"] == ["new+"]
    with pytest.raises(ValueError, match="rosters"):
        groups({"J": ["new"], "H": ["new"]}, models, True)
    with pytest.raises(ValueError, match="rosters"):
        groups(rosters, models | {"x": row("x", 0)}, True)
