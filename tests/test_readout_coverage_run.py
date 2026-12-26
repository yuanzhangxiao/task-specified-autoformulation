"""An invented role passes through the same restart and replay paths."""

from dataclasses import replace

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import optimize
from scripts.readout_coverage import design, jobs, run
from scripts.stationary_control import fitting, review
from tests.test_readout_coverage_design import case


def inputs(c):
    inventory = design.inventory(c)
    role = inventory["roles"]["u1-y1"]
    form = design.screen(c, role, inventory["controls"])["forms"][0]
    options = {str(j): design.option(form, j) for j in (0, 1)}
    references = {}
    for label, opt in options.items():
        rule, _ = review.restriction(c, inventory["controls"], opt)
        references[label] = {
            "free": ids.content_hash(optimize.attempt(c.brief, c.data, opt, [])),
            "fixed": ids.content_hash(fitting.attempt(c.brief, c.data, opt, [], rule)),
        }
    return options, references, form


def test_full_binding_and_native_nominee_replay(tmp_path, monkeypatch):
    for k in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        monkeypatch.setenv(k, "1")
    c = case()
    opts, references, form = inputs(c)
    cases = {c.key: c}
    data = {c.key: ({"options": opts}, {})}

    def invoke(action, workers=1):
        return run.run(tmp_path, cases, data, {c.key: references}, action, workers)

    with pytest.raises(ValueError, match="prerequisite"):
        invoke("fit")
    invoke("plan")
    with pytest.raises(ValueError, match="workers"):
        invoke("fit", 4)

    def no_rerun(*a, **kw):
        raise AssertionError("Unexpected recomputation")

    monkeypatch.setattr(
        design, "screen", lambda *a: {"forms": [form], "regressions": 1}
    )
    roster = invoke("screen")
    monkeypatch.setattr(design, "screen", no_rerun)
    assert roster == invoke("screen")
    pin = invoke("fit", 2)
    detail = ids.read(tmp_path / "summary.json", pin)
    assert detail["assignments"] == 4
    result = detail["tasks"][c.key]["roles"]["u1-y1"]
    for arm in ("free", "fixed"):
        assert result[arm]["original_parity"] == 2
    assert pin == invoke("verify")
    assert pin == invoke("fit")
    references["0"]["free"] = "changed"
    with pytest.raises(ValueError, match="commitment"):
        invoke("fit")


def test_corrupt_or_missing_receipts_are_not_a_fit_on_verification(tmp_path):
    path = tmp_path / "bound.json"
    marker = {"training": "old"}
    with pytest.raises(ValueError, match="Missing"):
        jobs.bound(path, marker, lambda: None, True)
    saved = jobs.bound(path, marker, lambda: {"nmse": 0.1}, False)

    def stop():
        raise AssertionError("Unexpected optimizer")

    assert jobs.bound(path, marker, stop, False) == saved
    with pytest.raises(ValueError, match="assignment"):
        jobs.bound(path, {"training": "other"}, stop, False)
    path.write_text(path.read_text().replace("0.1", "0.2"))
    with pytest.raises(ValueError, match="digest"):
        jobs.bound(path, marker, stop, True)


def test_ineligible_constraint_free_only_and_no_archived_warm_start(tmp_path):
    c = replace(case(), old={"private": 1}, records={"fit": 2})
    inventory = design.inventory(c)
    inventory["controls"]["targets"]["y1"]["status"] = "contradictory_levels"
    role = inventory["roles"]["u1-y1"]
    result = design.screen(c, role, inventory["controls"])
    panel = {"tasks": {c.key: inventory}, "references": {c.key: {}}}
    roster = {
        ids.DIGEST: "check",
        "tasks": {c.key: {"nominations": {}, "roles": {"u1-y1": result}}},
    }
    tasks = list(run.assignments(tmp_path, {c.key: c}, panel, roster, False))
    assert len(tasks) == 2 * len(result["forms"])
    assert all(
        j.arm == "free" and not j.case.old and not j.case.records for _, j in tasks
    )
    with pytest.raises(ValueError, match="equilibrium"):
        jobs.execute(replace(tasks[0][1], arm="fixed"))
