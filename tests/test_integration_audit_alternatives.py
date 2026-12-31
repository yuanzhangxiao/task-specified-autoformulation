"""Offline feasibility counts across both nomination streams."""

from pathlib import Path

import pytest

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.integration_audit import alternatives as audit


def rule(*groups):
    return {"status": "screened", "minimal": list(groups), "noncomparable_pairs": 0}


def test_each_target_needs_only_one_complete_explanation():
    requirements = audit.requirements(
        {
            "temp": rule(["history:air", "history:heat"], ["history:relay"]),
            "recovery": rule(["history:heat"]),
            "level": rule([]),
        }
    )
    via = {("relay", "drive"), ("drive", "temp"), ("temp", "drive")}
    assert not audit.covers(via, requirements)
    assert audit.covers(via | {("heat", "recovery")}, requirements)
    direct = {("heat", "recovery"), ("heat", "temp")}
    assert not audit.covers(direct, requirements)
    assert audit.covers(direct | {("air", "temp")}, requirements)
    for table in [
        rule(),
        rule(["initial:later"]),
        rule([]) | {"noncomparable_pairs": 1},
    ]:
        with pytest.raises(ValueError):
            audit.requirements({"temp": table})


def template():
    option = {"model": {"flows": [{"effects": ["-state"], "factors": ["port"]}]}}
    edge = {"target": "state", "source": "port", "active": True}
    cost = {"loss": 1.04, "issues": [], "assessment": "supported"}
    trial = {"option": option, "result": {"loss": 1.04, "edges": [edge], "issues": []}}
    pool = {"trials": {"a": trial}, "costs": {"a": cost, "b": {"issues": ["domain"]}}}
    return pool, {"a": option, "b": option}, {"state": (frozenset(["port"]),)}


def test_activity_support_and_band_can_fail_separately():
    pool, roster, req = template()

    def counts(loss=1.0, covered=True):
        return list(audit.inspect(pool, roster, req, loss, covered).values())

    assert counts() == [2, 1, 1, 1, 1]
    assert counts(0.5) == [2, 1, 1, 1, 0]
    assert counts(covered=False) == [2, 1, 1, 0, 0]
    pool["costs"]["a"]["assessment"] = "unresolved"
    assert counts() == [2, 1, 1, 0, 0]
    pool["trials"]["a"]["result"]["edges"][0]["active"] = False
    assert counts() == [2, 1, 0, 0, 0]
    pool["costs"]["a"]["loss"] = 1.2
    with pytest.raises(ValueError, match="Mismatched"):
        counts()


def test_reject_invalid_or_unbound_start():
    pool, roster, groups = template()
    with pytest.raises(ValueError, match="incumbent"):
        audit.inspect(pool, roster, groups, float("nan"), True)
    with pytest.raises(ValueError, match="Unmatched"):
        audit.inspect(pool, {}, groups, 1.0, True)
    pool["trials"]["a"]["result"]["edges"][0]["target"] = "other"
    with pytest.raises(ValueError, match="outside"):
        audit.inspect(pool, roster, groups, 1.0, True)


def test_assignment_counts_exclude_duplicate_endpoints():
    pool, roster, groups = template()
    active = audit.inspect(pool, roster, groups, 1.0, True)
    empty = audit.inspect(pool, roster, {"other": (frozenset(["port"]),)}, 1.0, True)
    report = audit.aggregate(
        [{"counts": row, "final": False, "final_band": 0} for row in (active, empty)]
    )
    assert (
        report["declared"]
        == report["within_band"]
        == report["empty_later_cleared"]
        == 1
    )
    assert report["assignments"] == 2
    assert not report["within_final_band"]


def test_alternatives_bind_both_accuracy_references_and_archived_decision(tmp_path):
    source, base, later, out = (tmp_path / name for name in ("a", "b", "c", "d"))
    job = "example/s8"
    folder = base / "fits" / job / "frozen"
    pool, roster, _ = template()
    pool["nominations"] = ids.write(
        folder / "initial/nominations.json", {"slots": roster}
    )[ids.DIGEST]
    prev = ids.write(folder / "initial/pool.json", pool)[ids.DIGEST]
    frozen = ids.write(folder / "result.json", {"pool": prev, "covered": True})[
        ids.DIGEST
    ]
    lock = p.save(
        later / "training/lock.json",
        {"jobs": {job: {"models": {"frozen.s8": frozen}}}},
    )
    plan = p.save(
        source / "plan.json",
        {
            "training": lock,
            "code": {"training.py": p.sha(Path(audit.training.__file__))},
        },
    )
    result = {
        "queue": {"counts": {"charged": 2}},
        "stages": {
            "initial": {"loss": 1.0, "old_point": True},
            "combined": {"loss": 0.5, "old_point": False},
        },
    }
    stamp = p.save(
        source / "training" / (job + ".json"),
        {"job": job, "result": result, "plan": plan},
    )
    pin = p.save(
        source / "report.json",
        {
            "plan": plan,
            "jobs": {job: stamp},
            "systems": {"example": {"source_sets": {"state": rule(["history:port"])}}},
        },
    )
    before = audit.run(source, pin, base, later, out)
    assert before["initial_conflict"]["within_band"] == 1
    assert before["initial_conflict"]["within_final_band"] == 0
    assert before["final_conflict"]["assignments"] == 0
    assert before == audit.run(source, pin, base, later, out, verify=True)
    (folder / "initial/pool.json").write_text("{}")
    with pytest.raises(ValueError):
        audit.run(source, pin, base, later, out, verify=True)
