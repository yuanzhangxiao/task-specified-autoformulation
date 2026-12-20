import pytest

from scripts.turn_distance.choice import blocks, order, shortlist


def row(a, b, c=0, *, conflict=False, fail=False):
    return {
        "size": 4,
        "lost_pairs": ["pair"] if conflict else [],
        "lost_peaks": ["a"] if fail else [],
        "blocks": {"level": a, "shape": b, "response:q": c},
    }


def test_frontier_and_guards():
    options = {
        "base": row(5, 4),
        "both": row(2, 2),
        "even": row(2.3, 1.9),
        "one": row(1, 7),
        "lost": row(0.4, 1, conflict=True),
        "bad": row(0.9, 0.2, fail=True),
        "gain": row(3, 1, 0.05),
    }
    r = order("base", options)
    assert r["choices"] == {
        "pareto": "even",
        "level": "one",
        "shape": "gain",
        "prior": "base",
    }
    assert r["frontier"] == ["both", "even", "gain", "one"]


def test_hold_ties_and_block_mismatches():
    options = {"base": row(2, 2), "tie": row(2, 2), "worse": row(3, 1)}
    assert order("base", options)["choices"]["pareto"] == "base"
    options["tie"]["blocks"].pop("shape")
    with pytest.raises(ValueError):
        order("base", options)
    with pytest.raises(ValueError):
        order("base", {"base": row(0, 0, conflict=True)})


def test_other_inputs_are_separate():
    def p(d, r):
        return {"driver": d, "informative": True, "relative_rmse": r}

    stage = {
        "nmse": 1,
        "changes": [p("first", 3), p("second", 1), p("second", 3), p("third", 2)],
    }
    assert blocks(stage, {"f": {"x": 1, "y": 3}, "g": {"x": 0, "y": 2}}, "first") == {
        "level": 1,
        "shape": 1.5,
        "response:second": 5,
        "response:third": 4,
    }


def test_shortlist():
    def t(a, eligible=True):
        return {
            "metrics": {"domains": [], "losses": [0, 2 * a], "nmse": a},
            "audit": {"eligible": eligible},
        }

    assert shortlist(
        {"ok": t(1), "edge": t(2), "far": t(3), "bad": t(0.01, False)}
    ) == ["edge", "ok"]
    assert shortlist({}) == []
