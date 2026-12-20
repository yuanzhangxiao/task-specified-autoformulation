"""Training-only assembly, numerical controls and offline proposal replay."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import trajectory_function_fitting as solver
from scripts import prompt_20b_transport as transport
from scripts.curve_families import fit, parents, prepare, run, search, tangent
from tests.test_candidate_fitting import _case
from tests.test_prompt_20b_transport import reply
from tests.test_prompt_20b_transport import run as fake_worker

pytest.importorskip("casadi")


def setup():
    c, s, t = _case()
    c.update(
        mode="system",
        directions=[],
        descriptions=dict.fromkeys(("d", "u", "v"), "signal"),
    )
    s["evidence"]["assignments"] = []
    # A small model with a shared start and a known missing saturating term.
    s["graph"]["sources"]["y"].append("y")
    s["formula"]["equations"]["y"] += "-0.15*y"
    for j, row in enumerate(t):
        row["time"] = np.linspace(0, 2, 13).tolist()
        row["targets"]["y"] = [3.0] * len(row["time"])
        row["inputs"] = {
            k: np.linspace(0.1, 0.1 + (j + 1) * i, 13).tolist()
            for i, k in enumerate(["d", "u", "v"], 1)
        }
    case = {
        "spec": s,
        "contract": c,
        "target": "y",
        "rows": t,
        "drivers": ["d", "u", "v", "y"],
        "prompt": "An unnamed system.",
    }
    latent, key = search.append(s, "y", "tanh(d)*tanh(y)")
    latent["formula"]["parameters"][key] = 0.3
    actual = parents.engine(case, latent, 8)
    for row, (y, _) in zip(
        t, actual.model.run(actual.records, actual.start), strict=True
    ):
        row["targets"]["y"] = y.ravel().tolist()
    slots, patterns, meta = parents.samples(case)
    return {"case": case, "slots": slots, "patterns": patterns, **meta}


def test_proposal_is_inert_until_checked_and_bound(tmp_path):
    box = setup()
    packet = prepare.request(box["case"], box["patterns"])
    transport.prepare(tmp_path / "20b", {"e00": packet})
    manifest = {
        "tasks": {"case": {"label": "e00"}, "other": {"status": "not eligible"}}
    }
    with pytest.raises(ValueError, match="Incomplete"):
        run.suggestions(tmp_path, manifest)
    fake_worker(
        tmp_path / "20b",
        lambda _, body: reply(
            body, '{"first":"Y*exp(-X**2)","second":"X/(1+Y**2)","third":"X+other"}'
        ),
    )
    info = run.suggestions(tmp_path, manifest)["e00"]
    assert info["forms"] == ["Y*exp(-X**2)", "X/(1+Y**2)"]
    fake_worker(tmp_path / "20b", lambda *_: pytest.fail("Duplicate call"))
    assert run.suggestions(tmp_path, manifest)["e00"] == info


def test_stages_reach_the_identical_pool_and_menu_ignores_unrelated_proposals():
    slots = setup()["slots"]
    wide = search.menu(slots, search.families("wide", 0))
    sets = [
        search.menu(slots, search.families("progressive", i))
        for i in range(search.ROUNDS)
    ]
    assert sets[0].keys() < sets[1].keys() < sets[2].keys() == wide.keys()
    assert search.families("refit", 1, ("X",)) == ()
    for i in range(search.ROUNDS):
        assert search.menu(slots, search.families("small", i)) == sets[0]
    assert not (set(search.families("wide", 1, ("X+Y",))) & {"X+Y"})
    new = search.menu(slots, search.families("combined", 1, ("X/(1+Y**2)",)))
    assert new.keys() > wide.keys()
    with pytest.raises(ValueError):
        search.families("proposed", 1, ("X",) * 4)


def test_zero_addition_is_nested_and_immutable():
    box = setup()
    case = box["case"]
    e = parents.engine(case, case["spec"])
    pool = search.menu(box["slots"], ("X/(1+Y**2)",))
    ranking = search.rank(e, pool, set())
    expr = ranking["chosen"]["expression"]
    assert ranking["chosen"]["local_reduction"] > 0
    assert search.rank(e, pool, set(pool))["chosen"] is None
    spec = deepcopy(e.spec)
    child, key = search.append(spec, "y", expr)
    assert key in tangent.gains(parents.engine(case, child))
    assert spec == e.spec
    assert child["graph"] == spec["graph"]
    v = parents.engine(case, child)
    for (y, _), (z, _) in zip(
        e.model.run(e.records, e.start), v.model.run(v.records, v.start), strict=True
    ):
        np.testing.assert_array_equal(y, z)
    with pytest.raises(ValueError, match="needs"):
        search.append(spec, "y", "abs(other)")
    shuffled = deepcopy(case)
    shuffled["rows"][0]["trajectory_id"] = "test_001"
    with pytest.raises(ValueError, match="unique train"):
        parents.samples(shuffled)


def test_restart_after_a_failed_attempt_never_advances_it(tmp_path, monkeypatch):
    box = setup()
    parent = box["case"]["spec"]
    ref = fit.reference(box["case"])
    assert not fit.accept([])

    def failure(*_):
        raise ArithmeticError("stop")

    monkeypatch.setattr(fit.recovery_feedback, "_solve", failure)
    bad = run.matched(tmp_path, "unit", box, ref, "proposed", {"forms": ["X/(1+Y**2)"]})
    assert bad["solves"] == 2 * search.ROUNDS
    assert bad["selected"] == parent and not bad["edits"]
    monkeypatch.setattr(fit, "trial", lambda *a: pytest.fail("repeated fit"))
    again = run.matched(
        tmp_path, "unit", box, ref, "proposed", {"forms": ["X/(1+Y**2)"]}
    )
    assert again == bad
    with pytest.raises(ValueError, match="Checkpoint"):
        run.matched(
            tmp_path, "changed", box, ref, "proposed", {"forms": ["X/(1+Y**2)"]}
        )
    no_reply = run.matched(tmp_path, "x", box, ref, "proposed", {"forms": []})
    assert no_reply["solves"] == 0 and no_reply["selected"] == parent


def test_generalization_of_binding_and_gate():
    box = setup()
    c = box["case"]
    baseline = fit.reference(c)
    r = baseline["report"]
    assert not fit.protections(r, r)
    bad = deepcopy(r)
    bad["fit"]["effective_sources"]["y"].remove("u")
    assert "changed active graph" in fit.protections(r, bad)
    low = deepcopy(r)
    low["nmse"] = 0.0
    low["events"]["train_0"]["y"] += 1.0
    assert fit.protections(r, low)
    parent = c["spec"]
    assert solver.validate_formula(parent["graph"], parent["formula"])


def test_reject_incompatible_scope():
    assert (
        parents.intake({"equations": {}, "layout": {"initial": ["a", "b"]}}, "", [])[1]
        is None
    )
    assert (
        parents.intake({"equations": {}, "layout": {"initial": ["a"]}}, "", [])[1]
        is None
    )
