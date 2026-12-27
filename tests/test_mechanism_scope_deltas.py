"""A loss attributable to an undecided role is not a loss of optionality."""

import pytest

from scripts.mechanism_scope import deltas


def system(name, role, loss):
    selected = {"key": "a", "validation": 0.125, "supported": True}
    worse = {"key": "b", "validation": loss, "supported": False}
    return {
        "system": name,
        "scope": {
            "clauses": [
                {
                    "citation": "b",
                    "source": "x",
                    "target": "x",
                    "kind": "p",
                    "role": role,
                }
            ]
        },
        "assignments": [
            {
                "control": "b",
                "revision": "a",
                "used": "a" if role == "required" else "b",
                "origins": [["b", "x", "x", "p"]],
            }
        ],
        "table": {
            "combined/primary": selected,
            "previous_revision/primary": selected | {"supported": False},
            "required_only/primary": selected if role == "required" else worse,
            "control/primary": worse,
        },
        "trials": {
            "a": {"previous": {"supported": False}, "current": {"supported": True}}
        },
    }


def test_paired_attribution():
    rows = [
        system("x", "optional", 0.25),
        system("y", "review", 1.125),
        system("z", "required", 6),
    ]
    summary = deltas.contrast(rows)
    assert summary["hold"] == summary["final"] == 3 and not summary["reselected"]
    assert summary["parts"]["optional"]["mean_contribution"] == 0.125 / 3
    assert summary["parts"]["review"]["mean_contribution"] == 1 / 3
    assert summary["total_gain"] == 0.375
    with pytest.raises(ValueError, match="duplicated"):
        deltas.contrast(rows * 2)
    rows[0]["assignments"][0]["used"] = "a"
    with pytest.raises(ValueError, match="membership"):
        deltas.contrast(rows)


def test_merging_schedules_rejects_mismatched_votes_and_curves():
    first = {"clock": [1, 2], "models": {"A": [0, 1]}}
    other = first | {"models": {"B": [0, 2]}}
    assert deltas.traces([first], [other])[0]["models"] == {"A": [0, 1], "B": [0, 2]}
    with pytest.raises(ValueError, match="events"):
        deltas.traces([first], [other | {"clock": [1, 3]}])
    with pytest.raises(ValueError, match="Same fit"):
        deltas.traces([first], [other | {"models": {"A": [1, 1]}}])
