"""Diagnostics can reproduce a curve without conferring mechanistic status."""

import math

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.forecast_all import graph


def _model():
    return {
        "spec": {
            "graph": {
                "variable_types": {"y": "differential"},
                "sources": {"y": ["y", "rate"]},
                "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
            },
            "formula": {
                "equations": {"y": "-rate*y"},
                "initializers": {},
                "parameters": {},
            },
        },
        "parameters": {},
        "steps": 2,
        "scales": {"y": 1.0},
        "domains": {"y": "positive"},
    }


def _row():
    return {
        "trajectory_id": "train_001",
        "time": [0, 1, 2],
        "targets": {"y": [1.0, math.exp(-8), math.exp(-16)]},
        "covariates": {"rate": 8.0},
        "inputs": {},
        "auxiliaries": {},
    }


def test_verify_fixed_covariate_and_never_fabricate_missing_sources():
    c = {
        "auxiliaries": [],
        "external_inputs": [],
        "fixed_covariates": ["rate", "other"],
    }
    s = _model()["spec"]
    row = _row()
    updated, extra = graph.input_closure(c, s, [row])
    assert updated["auxiliaries"] == extra == ["rate"]
    assert c["auxiliaries"] == [] and row["auxiliaries"] == {}
    with pytest.raises(ValueError, match="Unverified"):
        graph.input_closure(c, s, [dict(row, covariates={})])
    with pytest.raises(ValueError, match="Unverified"):
        graph.input_closure(c | {"fixed_covariates": []}, s, [row])


def test_graph_refinement_holds_coefficients_fixed_and_never_reads_future():
    m = _model()
    event = _row()
    prediction, check = graph.predict(m, inputs(event))
    assert check["steps"] > 2 and check["warnings"] == []
    assert prediction["y"] == pytest.approx(event["targets"]["y"], abs=1e-4)
    event["targets"]["y"][1] = 1e10
    assert graph.predict(m, inputs(event)) == (prediction, check)
    assert graph.assess(m, [event])["nmse"] > 1e19
    assert m["steps"] == 2
    with pytest.raises(ValueError, match="Invalid numerical"):
        graph.assess(m | {"parameters": {"ghost": 1}}, [event])


def test_finite_sign_violation_remains_visible():
    m = _model()
    m["spec"]["formula"]["equations"]["y"] = "-rate-y"
    pred, check = graph.predict(m, inputs(_row()))
    assert pred["y"][-1] < 0 and check["warnings"]
    with pytest.raises(ValueError, match="Different training"):
        graph.endpoints({}, m["spec"], [_row()], {"input_sha256": "bad"})
