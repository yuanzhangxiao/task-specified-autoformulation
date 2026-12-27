"""Differentiate a mathematical effect from a structural obligation."""

from copy import deepcopy

import pytest

from scripts.mechanism_effects import questions as q


def pair():
    return {
        "source": "u",
        "target": "y",
        "certificate": {
            "constant_direct": 1.0,
            "kernel": {"global": "nonpositive", "order": 1, "initial": "negative"},
            "invariant": None,
        },
        "measurements": {
            "via": {"direction": "negative"},
            "local": {"direction": "quiet"},
            "alignment": {"direction": "mixed"},
            "direct": {"direction": "positive"},
        },
    }


def test_weak_sign_does_not_prove_activity():
    weak = q.Sign("nonnegative")
    assert weak.verdict("positive") == "weak_bound"
    assert weak.verdict("negative") == "ruled_out"
    assert weak.verdict("active") == weak.verdict("zero") == "open"
    for request in ("negative", "positive", "active"):
        assert q.ZERO.verdict(request) == "ruled_out"
    assert q.ZERO.verdict("zero") == "proved"
    with pytest.raises(ValueError):
        q.Sign("nonnegative", "negative")
    with pytest.raises(ValueError):
        q.Sign().verdict("often")


def test_delayed_contribution_and_instantaneous_zero():
    p = pair()
    a = q.ask(p, None, "rate", "via", "negative")
    assert a["analytic"] == "proved" and a["grid"] == "one_sign"
    b = q.ask(p, None, "rate", "local", "zero")
    assert b["analytic"] == "proved" and b["grid"] == "no_signal"
    assert q.ask(p, None, "rate", "via", "zero")["analytic"] == "ruled_out"
    # A kernel with both signs does not imply its integral reverses.
    p["certificate"]["kernel"]["global"] = "changes"
    assert q.ask(p, None, "rate", "via", "negative")["analytic"] == "open"
    assert q.ask(p, None, "rate", "via", "positive")["analytic"] == "ruled_out"
    assert q.ask(p, None, "rate", "via", "active")["analytic"] == "proved"


def test_qualified_opposition_and_misaligned_ports():
    p = pair()
    p["measurements"]["alignment"]["direction"] = "negative"
    assert q.ask(p, None, "level", "alignment", "negative")["analytic"] == "proved"
    assert q.ask(p, None, "rate", "alignment", "negative")["analytic"] == "open"
    routes = {
        "source": "u",
        "target": "y",
        "certificates": {
            "bypass": {"bound": "positive"},
            "internal": {
                "bound": "mixed",
                "step": {"global": "nonpositive", "initial": "negative"},
            },
        },
    }
    assert q.ask(p, routes, "rate", "alignment", "negative")["analytic"] == "weak_bound"
    with pytest.raises(ValueError):
        q.ask(p, routes | {"source": "v"}, "rate", "via", "active")
    with pytest.raises(ValueError):
        q.ask(p, None, "rate", "free", "active")


def test_proposal_status_remains_intact_for_bypass_and_process_claims():
    raw = [
        {"kind": k, "source": "u", "target": "y", "status": "conflict", "veto": True}
        for k in ["exclusive_relay", "shared_loss", "negative_relay", "increases_rate"]
    ]
    old = {"process": {"findings": raw}}
    before = deepcopy(old)
    items = q.companions(old, {"pairs": [pair()], "endpoint": "level"}, {})
    assert old == before
    assert all(a["status"] == "conflict" and a["veto"] for a in items)
    assert items[0]["scope"] == "unavailable_intervention"
    assert items[1]["scope"] == "structural_check"
    assert items[2]["effect"]["analytic"] == "proved"
    assert items[3]["scope"] == "unavailable_intervention"
    assert q.observed("mixed", "positive") == "both_signs"
    assert q.observed("negative", "zero") == "counterexample"
    assert q.observed("unresolved", "active") == "unresolved"
