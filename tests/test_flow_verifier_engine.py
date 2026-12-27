"""Public task, ordinary fitted record, formal reading and measurement law suffice."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.flow_verifier import engine, language
from scripts.independent_verifier import training
from scripts.process_evidence import coordinates, optimize
from tests.test_feedback_paths_fit import oscillator
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_coordinates import varying
from tests.test_process_evidence_interpret import B


def reading(kind):
    q = language.Claim(kind, "u1", "y1", "none" if kind == "path" else "internal")
    return {
        "L2": {
            "quote": "latent instrument",
            "claims": [asdict(q)],
            "size": "none",
            "remaining": [],
            "explanation": "A mediated action was proposed.",
        }
    }


def test_strict_endorsement_and_nonbinding_quantitative_evidence():
    rows, m = oscillator()
    t = training.Training.prepare(B, rows)
    trial = {"result": training.sparse_fit(t, m, 0), "option": {"model": asdict(m)}}
    roles = reading("path")
    bound = {
        "target": "y1",
        "feature": "peak",
        "lower": 1e4,
        "upper": 1e6,
        "role": "optional",
    }
    noise = law() | {"target_sd": {"position": 0.02}}
    a = engine.assess(t, {"candidate": trial}, roles, noise, limits=[bound])
    r = a["models"]["candidate"]
    assert r["optional"][0]["status"] == "conflict"
    assert r["endorsable"] and a["selection"]["scientific"]["key"] == "candidate"
    b = engine.assess(
        t, {"candidate": trial}, roles, noise, limits=[bound | {"role": "required"}]
    )
    assert (
        not b["models"]["candidate"]["endorsable"]
        and b["selection"]["scientific"] is None
    )
    roles["L2"]["remaining"] = ["unknown physical identity"]
    c = engine.assess(t, {"candidate": trial}, roles, noise)
    assert c["models"]["candidate"]["grade"] == "supported"
    assert not c["models"]["candidate"]["endorsable"]
    assert c["selection"]["decision"] == "interpretation_gap"
    with pytest.raises(ValueError):
        engine.assess(t, {}, roles, noise)


def test_algebraic_readout_without_matched_interventions():
    b, rows, _ = varying()
    t = training.Training.prepare(replace(b, text=B.text), rows)
    spec = coordinates.Link("linear", "level", "linear", 1.0, "u1", "y1")
    result = optimize.audit_link(b, t.data, spec, np.array([0.1, 0.2, -0.05]))
    fit = {"option": {"readout": asdict(spec)}, "result": result}
    req = reading("opposing_recovery")
    noise = law() | {"target_sd": {"position": 0.0}}
    info = engine.assess(t, {"lead": fit}, req, noise)
    assert info["models"]["lead"]["checks"][1]["basis"] == "no_matched_steps"
    assert not info["models"]["lead"]["endorsable"]
    assert info["selection"]["scientific_first"]["status"] == "provisional"
    assert info["selection"]["scientific"] is None
    result["loss"] += 1
    with pytest.raises(ValueError, match="loss"):
        engine.assess(t, {"lead": fit}, req, noise)
