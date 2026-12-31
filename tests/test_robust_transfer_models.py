"""Removing a state must not remove a required mediation or a history witness."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.feedback_paths import graph
from scripts.flow_verifier import engine
from scripts.independent_verifier.training import Training
from scripts.joint_fitting import recovery
from scripts.model_discovery.inputs import Problem
from scripts.protected_functions import diagnosis
from scripts.robust_transfer import models
from tests.test_feedback_paths_fit import oscillator
from tests.test_flow_verifier_engine import reading
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B
from tests.test_protected_functions_diagnosis import _row
from tests.test_rivals_grammar import problem


def one(kind="path"):
    b = replace(
        B,
        task=problem(
            ["drive"],
            ["position"],
            [{"source": "drive", "target": "position", "kind": "path"}],
            ["load"],
        ),
    )
    t = Training.prepare(b, [_row(i, [1 + i, 2 + i, 3 + i]) for i in range(4)])
    c = engine.context(
        t,
        reading(kind),
        law() | {"post_start_errors": "none", "target_sd": {"position": 0.0}},
    )
    return Problem(t, c, (), {})


def observed():
    return asdict(
        models.Observed(
            (),
            (
                graph.Flow(("+y1",), "level", ("u1",), True),
                graph.Flow(("-y1",), "level", ("y1",)),
            ),
        )
    )


def test_last_hidden_is_not_required_by_a_plain_path_or_implied_by_its_name():
    p = one()
    t = p.data
    raw = observed()
    f = models.build(t.brief, raw, None)
    v = recovery.assess(t.brief, t.data, f, np.array([0.1, 0.1]))
    assert not v["issues"]
    review = models.review(p, raw, None, v)
    assert review["grade"] == "supported" and review["cost"] == [0, 2, 0]
    assert (
        len(models.equations(t.brief, {"result": v, "model": raw, "addition": None}))
        == 1
    )
    with pytest.raises(ValueError, match="path review"):
        models.review(one("route_via"), raw, None, v)
    with pytest.raises(ValueError, match="Missing"):
        models.build(B, raw, None)
    with pytest.raises(ValueError, match="function correction"):
        models.build(t.brief, raw, {"x": 42})
    with pytest.raises(ValueError, match="Invalid bounded"):
        models.allowed(t, f, [0.1, -1], False)
    with pytest.raises(ValueError, match="changed edge"):
        models.review(p, raw, None, v | {"edges": []})


def test_zero_hidden_still_rejects_undefined_factors_and_duplicated_processes():
    g = observed()
    a, b = g["flows"]
    with pytest.raises(ValueError, match="Duplicate"):
        models.restore(
            one().data.brief, dict(g, flows=[a, b, b | {"effects": ["+y1"]}])
        )
    with pytest.raises(ValueError, match="Unbound"):
        models.restore(one().data.brief, dict(g, flows=[a, b | {"factors": ["z1"]}]))


def test_projection_is_available_before_fitting_and_includes_no_hidden_models():
    t = one().data
    raw = observed()
    g = asdict(oscillator()[1])
    anchor = diagnosis.audit(t, g, 0.1)
    assert models.floor(t, raw)["y1"] == models.floor(t, g)["y1"] == anchor["bound"] > 0
    with pytest.raises(ValueError):
        models.floor(replace(t, noisy=True), raw)
    with pytest.raises(ValueError):
        models.floor(replace(t, measured=np.zeros_like(t.measured)), raw)
