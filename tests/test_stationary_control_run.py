"""Check the public role-based plan, saved attempts and replay on a toy panel."""

import json
from copy import deepcopy

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import loss, optimize, study
from scripts.stationary_control import fitting, review, run
from tests.test_stationary_control_fitting import fixture


def panel(tmp_path):
    b, rows, data, option, _, claims = fixture()
    case = study.Case("unfamiliar", b, data, rows, {}, {}, claims, "binding")
    contrasts = loss.projections(b, rows, claims["process"])
    record = ids.write(tmp_path / "free.json", optimize.attempt(b, data, option, []))
    job = {"options": {"a": option}, "contrasts": contrasts}
    return {case.key: case}, {case.key: (job, {"a": record})}


def test_run_cached_and_verified_without_extra_optimization(tmp_path, monkeypatch):
    folder = tmp_path / "new"
    cases, book = panel(tmp_path)
    with pytest.raises(ValueError):
        run.run(folder, cases, book, "fit")
    pin = run.run(folder, cases, book, "plan")
    with pytest.raises(ValueError, match="Missing"):
        run.run(folder, cases, book, "verify")
    done = run.run(folder, cases, book, "fit")
    summary = ids.read(folder / "summary.json", done)
    assert summary["plan"] == pin
    row = summary["tasks"]["unfamiliar"]["table"]["a"]
    for mode in ("free", "fixed"):
        assert row[mode]["process"] == "supported"
        assert (
            row[mode]["absolute"] == row[mode]["controlled"] == row[mode]["joint"] == 2
        )
        assert row[mode]["nmse"] < 1e-12
    assert abs(row["fixed"]["equilibrium"]["gap_sd"]) < 1e-12

    def forbidden(*args):
        raise AssertionError("Repeated fit")

    monkeypatch.setattr(fitting, "attempt", forbidden)
    assert run.run(folder, cases, book, "fit") == done
    assert run.run(folder, cases, book, "verify") == done
    path = folder / "slots" / "unfamiliar" / "a.json"
    data = json.loads(path.read_text())
    data["fit"]["diagnostic"]["calls"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="digest"):
        run.run(folder, cases, book, "verify")


def test_missing_readouts_and_unavailable_controls_retained(tmp_path):
    cases, book = panel(tmp_path)
    key = next(iter(cases))
    case = cases[key]
    job, records = book[key]
    empty = deepcopy(job)
    empty["options"] = {}
    observed = run.roster(cases, {key: (empty, {})})[key]
    assert observed["slots"] == {}
    control = observed["controls"]
    control["targets"]["y1"]["status"] = "contradictory_levels"
    assert review.restriction(case, control, job["options"]["a"]) == (
        None,
        "contradictory_levels",
    )
    bad = deepcopy(records["a"])
    bad["diagnostic"]["budget"] -= 1
    with pytest.raises(ValueError, match="allowance"):
        review.assess(case, control, "a", bad, [], None)
    bad = deepcopy(records["a"])
    bad["result"]["theta"][0] += 0.01
    with pytest.raises(ValueError):
        review.assess(case, control, "a", bad, [], None)
    with pytest.raises(ValueError, match="Incomplete"):
        run.roster(cases, {})


def test_failed_slots_do_not_create_paired_credit():
    failed = {"issues": ["failed"], "calls": 3, "audit_integrations": 0}
    fault = {"design": {"objective": "ordinary"}, "free": failed, "fixed": None}
    summary = review.summarize({"a": fault, "b": fault | {"fixed": failed}})
    cells = summary["by_objective"]["ordinary"]
    assert cells["slots"] == 2 and cells["paired"] == 0
    assert cells["free"]["calls"] == 6 and cells["fixed"]["calls"] == 3
    assert cells["fixed"]["qualified"] == 0
    assert cells["free"]["best_nmse_slot"] is None
