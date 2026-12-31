"""No attribution by post hoc subgroup selection or hiding adverse substitutions."""

from copy import deepcopy

import pytest

from scripts.robust_transfer import ledger


def _reply(bad=False):
    return {
        "design": "a",
        "forecast": {
            "selected": "fit-id",
            "served": "persistence" if bad else "fit-id",
            "supported": not bad,
            "curve": {"fallback": bad, "targets": {"q": [0, 0]}},
            "issues": ["negative"] if bad else [],
        },
    }


def test_the_primary_can_never_be_replaced_when_healthy():
    old = _reply()
    same = deepcopy(old)
    ledger.compare_responses(old, same)
    same["forecast"]["curve"]["targets"]["q"][-1] = 1e-14
    with pytest.raises(ValueError, match="Changed valid"):
        ledger.compare_responses(old, same)
    bad = _reply(True)
    alt = deepcopy(bad)
    alt["forecast"]["served"] = "reserve"
    ledger.compare_responses(bad, alt)
    alt["forecast"]["supported"] = True
    with pytest.raises(ValueError, match="Invalid substitution"):
        ledger.compare_responses(bad, alt)
    alt["forecast"]["issues"] = []
    with pytest.raises(ValueError, match="Different primary"):
        ledger.compare_responses(bad, alt)


def row(key, rep, shared, cut, loss):
    def event(x, route):
        return {
            "nmse": x,
            "route": route,
            "issues": ["domain"] if route != "primary" else [],
        }

    return {
        "key": key,
        "rep": rep,
        "category": ledger.category(shared, cut),
        "scores": {
            "routed": 1.5,
            "polish": 1.0,
            "direct": 0.75,
            "compact": (0.75 if shared else 0.6 if cut else 0.9),
            "combined": 0.8,
            "shield": 0.5 * (1 + loss),
        },
        "events": {
            "routed": {"0": event(1, "primary"), "1": event(2, "persistence")},
            "shield": {"0": event(1, "primary"), "1": event(loss, "archived")},
        },
    }


def test_weights_and_repetitions_are_kept_for_opposing_effects():
    records = [
        row("a", 0, True, False, 3),
        row("a", 1, False, True, 0),
        row("b", 0, False, False, 2),
    ]
    result = ledger.attribution(records)
    c = result["compact-direct"]
    assert result["combined-routed"] == pytest.approx(-0.7)
    assert c["adopted_cut"]["contribution"] == pytest.approx(-0.05)
    assert c["different_without_cut"]["contribution"] == pytest.approx(0.05)
    assert result["sequence"]["compact-direct"] == pytest.approx(0)
    subset = ledger.failures(records, "shield")
    assert subset["outcome"] == {"tie": 1, "loss": 1, "win": 1}
    assert subset["distinct_requests"] == 2 and subset["affected"] == 3
    assert subset["panel_contribution"] == pytest.approx(-1 / 6)
    records[1]["events"]["shield"]["0"]["nmse"] = 0.99
    with pytest.raises(ValueError, match="rescored"):
        ledger.failures(records, "shield")


def test_absence_of_failure_does_not_create_a_percent_gain():
    a = row("a", 0, True, False, 2)
    for e in a["events"].values():
        for entry in e.values():
            entry.update(route="primary", nmse=0)
    s = ledger.failures([a], "shield")
    assert s["affected"] == 0 and s["conditional_relative"] is None
    assert s["previous_error_share"] is None
    assert ledger._situation([2, 4, 6], [1, 6, 9]) == "smaller"
    assert ledger._situation([1, 2, 3], [1, 3, 3]) == "larger"
    assert ledger._situation(None, None) == "not_comparable"
