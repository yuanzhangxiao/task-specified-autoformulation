"""A new rate is a hypothesis until both identity and behavior are established."""

import pytest

from scripts.hypothesis_expansion import balance_models, open_audit

CLAIM = {"onset": "flat_tangent", "after": "declining", "doubling": "less_than_twice"}


def answer(rate, output="z**2"):
    return {"status": "proposed", "row": {"rate": rate, "output": output}}


def test_only_matching_and_recoverable_balances_enter_fitting():
    a = open_audit.check(CLAIM, answer("g*x-z**3"))
    old = balance_models.check(
        CLAIM,
        {
            "status": "proposed",
            "row": {"drive": "v", "loss": "v**3", "readout": "v**2"},
        },
        {},
    )
    assert a["id"] == old["id"]
    assert a["family"] and a["gain_used"] and not a["control_shape"]
    w = open_audit.check(CLAIM, answer("g*x/(1+x)-z**2"))
    assert w["control_shape"]
    for eq in ("(g*x-z**3)/(1+z)", "x-z**3"):
        item = open_audit.check(CLAIM, answer(eq))
        assert item["status"] == "different_rate_verified" and not item["family"]
        assert item["gain_used"] == ("g" in eq)
        assert "id" not in item
    with pytest.raises(ValueError, match="Outside"):
        open_audit.check(CLAIM | {"after": "rising"}, answer("g*x-z**3"))


def test_open_contradiction_reasons_are_preserved():
    assert open_audit.check(CLAIM, answer("g*x-z**2"))["reason"] == "wrong_doubling"
    assert (
        open_audit.check(CLAIM, answer("g*x-z"))["reason"] == "incompatible_small_step"
    )
    assert (
        open_audit.check(CLAIM, answer("g*x*(1-z)-z"))["reason"]
        == "incompatible_small_step"
    )
    assert (
        open_audit.check(CLAIM, answer("g*x-z**2", "z"))["reason"]
        == "nonzero_initial_slope"
    )
    assert open_audit.check(CLAIM, answer("g*x-z**2", "x+z"))["reason"] == "onset_jump"
    assert open_audit.check(CLAIM, answer("g*x-z/(1+z)"))["status"] == "contradiction"
    assert open_audit.check(CLAIM, answer("g*(x-z**2)"))["reason"] == "wrong_doubling"
    assert (
        open_audit.check(CLAIM, answer("g*x-z**3", "sqrt(z)"))["status"]
        == "outside_grammar"
    )
    assert (
        open_audit.check(CLAIM, answer("g*x/(1+(x-z)**2)-z**3"))["status"]
        == "domain_unresolved"
    )
    assert open_audit.check(CLAIM, answer("g*x*(1-z)-z**2"))["status"] == "unresolved"


def test_slot_counts_retain_declines_and_unchanged_assigned_roles():
    db = {
        "roles": {"mechanical": {}, "optical": {}},
        "slots": [
            {"claim": CLAIM, "role": "optical"},
            {"claim": CLAIM, "role": "mechanical"},
        ],
    }
    rows = [{"request": "r", "slot": 0}, {"request": "s", "slot": 1}]
    raw = {"r": answer("g*x-z**3"), "s": answer("g*x-z**3") | {"status": "declined"}}
    outcome = open_audit.inspect(db, rows, raw)
    assert outcome["counts"] == {"certified": 1, "declined": 1}
    assert len(outcome["roles"]["optical"]) == 1 and not outcome["roles"]["mechanical"]
    with pytest.raises(ValueError, match="count"):
        open_audit.inspect(db, rows[:1], raw)
    with pytest.raises(ValueError, match="count"):
        open_audit.inspect(db, rows, raw | {"orphan": raw["s"]})
