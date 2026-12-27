"""Check the non-archival verifier on an unrelated driven oscillator."""

from dataclasses import asdict, replace

import pytest

from scripts.flow_verifier import language, verify
from scripts.flow_verifier.features import Bound
from scripts.flow_verifier.quantities import Limit
from scripts.independent_verifier import training
from tests.test_feedback_paths_fit import oscillator
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B


def test_assess_fresh_fit_preserves_roles_and_keeps_optional_data_apart():
    rows, model = oscillator()
    t = training.Training.prepare(B, rows)
    trial = {
        "result": training.sparse_fit(t, model, 0),
        "option": {"model": asdict(model)},
    }
    c = language.Claim("route_via", "u1", "y1", "internal")
    opt = language.Claim("removal_via", "y1", "y1", "internal", "optional")
    line = {
        "quote": "latent instrument",
        "claims": [asdict(v) for v in [c, opt]],
        "size": "none",
        "remaining": [],
        "explanation": "Check the ordered route.",
    }
    program = language.compile_program(B, {"L2": line})
    error = law() | {"target_sd": {"position": 0.02}}
    quantities = (Limit("y1", Bound("peak", 1e7, 1e8, "optional")),)
    ctx = verify.Context.build(t, program, error, 4.0, 0, quantities)
    result = verify.assess(t, trial, ctx)
    assert len(result["checks"]) == 2
    assert result["checks"][0]["status"] == "consistent"
    assert result["checks"][1]["basis"] == "no_ordered_route"
    assert result["optional"][0]["status"] == "unresolved"
    assert result["optional"][1]["status"] == "conflict"
    with pytest.raises(ValueError):
        verify.Context.build(
            t, program, error, 4.0, 0, (Limit("z1", Bound("peak", 1.0, 2.0)),)
        )
    trial["result"]["loss"] += 1.0
    with pytest.raises(ValueError):
        verify.Fit.restore(t, trial, ())


def test_missing_sufficient_witness_does_not_prove_absence():
    c = language.Claim("route_via", "u1", "y1", "internal", "forbidden")
    assert (
        verify.apply_role(c, {"status": "conflict", "basis": "no_ordered_route"})[
            "status"
        ]
        == "consistent"
    )
    assert (
        verify.apply_role(
            c, {"status": "unresolved", "basis": "unconfirmed_transmission"}
        )["status"]
        == "unresolved"
    )
    assert (
        verify.apply_role(c, {"status": "consistent", "basis": "ordered"})["status"]
        == "conflict"
    )
    assert (
        verify.apply_role(
            replace(c, role="required"),
            {"status": "conflict", "basis": "no_ordered_route"},
        )["status"]
        == "conflict"
    )
