"""Capacity probes and incomplete readings cannot improve a recommendation."""

import pytest

from scripts.verification_feedback import choices, decisions, priority


def row(loss, status):
    claim = {
        "kind": "path",
        "status": status,
        "citation": "X",
        "source": "a",
        "target": "b",
        "actor": "none",
        "role": "required",
        "basis": "test",
        "evidence": {},
        "veto": False,
    }
    return {
        "loss": loss,
        "checks": [claim],
        "cost": [1, 1],
        "grade": {
            "consistent": "supported",
            "unresolved": "unresolved",
            "conflict": "conflicting",
        }[status],
    }


def packet(complete=True):
    rows = {"first": row(0.1, "unresolved"), "second": row(0.4, "conflict")}
    return {
        "selection": "first",
        "jobs": {"first": ["primary"], "second": ["conflicting"]},
        "panel": "test",
        "rows": rows,
        "covered": complete,
        "fits": {},
        "refined": decisions.select(rows, complete),
    }


def trial(loss, status="consistent", protected=True, theta=1.0):
    return {
        "assessment": row(loss, status),
        "change": {"protected": protected},
        "result": {"issues": [], "theta": [theta], "loss": loss, "edges": []},
        "option": {"model": {"example": "typed"}},
    }


def test_only_the_forecast_can_trigger_and_coverage_remains_binding():
    p = packet()
    with pytest.raises(ValueError, match="Auxiliary"):
        choices.merge(p, "second", {"new": trial(0.001)})
    with pytest.raises(ValueError, match="Overwrites"):
        choices.merge(p, "first", {"second": trial(0.001)})
    r = choices.merge(
        p, "first", {"x": trial(0.104), "v": trial(0.00001, protected=False)}
    )
    assert r["complete"]["primary"]["key"] == "x"
    p = packet(False)
    r = choices.merge(p, "first", {"x": trial(0.104)})
    assert not r["complete"]["scientific"]
    assert r["complete"]["primary"]["key"] == "first"
    assert r["declared"]["scientific"]["key"] == "x"


def test_primary_only_within_band_separate_recommendation_otherwise():
    p = packet()
    v = choices.merge(p, "first", {"x": trial(0.12)})
    assert v["complete"]["primary"]["key"] == "first"
    assert v["complete"]["scientific"]["key"] == "x"
    assert choices.merge(p, "first", {}) == p["refined"]


def test_materialize_independently_with_hashes_despite_repeated_slot_names():
    p = packet(False)
    picks = {}
    for j, a in enumerate(priority.ARMS):
        r = {"new": trial(0.01, theta=j + 0.2)}
        picks[a] = (choices.merge(p, "first", r), r)
    x = choices.seal(p, picks)
    assert (
        len(x["records"]) == 3 and len({i["key"] for i in x["choices"].values()}) == 3
    )
    assert all(
        not i["supported"] and i["grade"] == "supported" for i in x["choices"].values()
    )
    with pytest.raises(ValueError):
        choices.extract(p, {"x": trial(0.01, protected=False)}, "x")


def test_transitive_rejection_and_search_scope():
    p = packet()
    jobs = {k: {"roles": v, "action": "construct"} for k, v in p["jobs"].items()}
    calls = []

    def fetch(name, arm):
        calls.append((name, arm))
        return {"x": trial(0.04)}

    result = choices.run(p, jobs, fetch)
    assert calls == [("first", arm) for arm in priority.ARMS]
    assert len(result) == 4
    assert result["keep"][0]["complete"]["primary"]["key"] == "first"
    jobs["first"]["action"] = "no_edit"
    calls.clear()
    assert all(not r for _, r in choices.run(p, jobs, fetch).values())
    assert calls == []
    with pytest.raises(ValueError):
        choices.run(p, {}, fetch)


def test_current_numerical_recheck_closes_the_trigger_without_constructing():
    p = packet()
    p["panel"] = "current"
    p["original"] = p["refined"]
    p["rows"]["first"] = row(0.1, "consistent")
    p["refined"] = decisions.select(p["rows"], p["covered"])
    trigger = {"first": {"roles": ["primary"], "action": "no_edit"}}
    r = choices.run(p, trigger, None)
    assert not r["original"][0]["complete"]["primary"]["supported"]
    assert r["refined"][0]["complete"]["primary"]["supported"]
    trigger["first"]["action"] = "construct"
    with pytest.raises(ValueError):
        choices.run(p, trigger, None)
