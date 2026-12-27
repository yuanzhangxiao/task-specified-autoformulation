"""Interface replay must check both the entire slate and every finding."""

from dataclasses import asdict

import pytest

from scripts.flow_verifier import engine, fresh
from scripts.independent_verifier import training
from tests.test_feedback_paths_fit import oscillator
from tests.test_flow_verifier_engine import reading
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B


def test_public_evidence_reproduces_a_decision_and_flags_changed_mark():
    rows, m = oscillator()
    t = training.Training.prepare(B, rows)
    trial = {"result": training.sparse_fit(t, m, 0), "option": {"model": asdict(m)}}
    spec = reading("path")
    noise = law() | {"target_sd": {"position": 0.02}}
    batch = {"a": trial}
    stored = engine.assess(t, batch, spec, noise)["models"]
    args = (t, spec, noise, batch, {"level_q": 5.0, "pair_q": 0.0})
    assert fresh.compare(*args, stored)["a"]["same"]
    stored["a"]["checks"][1]["status"] = "unrelated"
    assert not fresh.compare(*args, stored)["a"]["same"]
    with pytest.raises(ValueError, match="Unpaired"):
        fresh.compare(*args, {})


def test_science_only_and_provisional_choices_are_compared():
    a = {"key": "a"}
    b = {"key": "b"}
    s = {"primary": a, "scientific": None, "scientific_first": {"choice": b}}
    pool = {
        "selection": {"complete": s},
        "models": {c: {"eligible": True} for c in "ab"},
    }
    assert fresh.slate(pool) == ["a", "b"]
    s["scientific"] = b
    assert fresh.slate(pool) == ["a", "b"]
    pool["models"]["b"]["eligible"] = False
    with pytest.raises(ValueError, match="ineligible"):
        fresh.slate(pool)
