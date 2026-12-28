"""One participant must clear the entire test at fixed parameters."""

from dataclasses import asdict

import pytest

from scripts.flow_verifier import engine
from scripts.independent_verifier import training
from scripts.verification_feedback import evidence
from tests.test_feedback_paths_fit import oscillator
from tests.test_flow_verifier_engine import reading
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B
from tests.test_verification_feedback_decisions import reading as statement


def test_refinement_at_fixed_point_requires_all_preconditions(monkeypatch):
    check = statement("opposing_recovery", reason="incomplete_counteraction")
    ok = {"pass": True}
    fail = {"pass": False, "reason": "mesh_uncertain"}
    check["evidence"].update(
        expected=[1, -1],
        fitted=[1, -1],
        matched=2,
        reproduced=2,
        missing_controls=False,
        attribution={"z1": [ok, fail], "z2": [fail, ok]},
    )

    def run(*args):
        return {"pass": args[-1] == "z2"}

    monkeypatch.setattr(evidence, "recheck", run)
    changed = evidence.refine(None, None, {}, check)
    assert changed["basis"] == "same_actor_two_solvers"
    assert changed["evidence"] == check["evidence"] and check["status"] == "unresolved"
    check["evidence"]["attribution"].pop("z2")
    assert evidence.refine(None, None, {}, check)["status"] == "unresolved"
    assert (
        evidence.refine(None, None, {}, check | {"role": "forbidden"})["status"]
        == "unresolved"
    )


def test_scientific_parity_for_unfamiliar_oscillator():
    rows, m = oscillator()
    t = training.Training.prepare(B, rows)
    trial = {"result": training.sparse_fit(t, m, 0), "option": {"model": asdict(m)}}
    ctx = engine.context(t, reading("path"), law() | {"target_sd": {"position": 0}})
    r = evidence.evaluate(t, ctx, trial)
    evidence.confirm(r, r)
    assert r["grade"] == "supported" and set(r["routes"]) == {"protect"}
    with pytest.raises(ValueError):
        evidence.confirm(r, r | {"loss": r["loss"] + 1})
