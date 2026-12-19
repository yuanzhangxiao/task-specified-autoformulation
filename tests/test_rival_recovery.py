"""Keep diagnostic competitors separate from fit admission."""

import json
from copy import deepcopy

import pytest

from scripts import rival_recovery as study
from tests.test_candidate_fitting import _case


def _inputs():
    contract, spec, train = _case()
    spec.pop("evidence")
    scales = study._engine(contract, spec, train, 0, 2).scales
    model = {"contract": contract, "fit": {"scales": scales, "rk4_substeps": 2}}
    return model, {"spec": spec}, train


def test_finite_recovery_fixed_support_and_replay():
    args = _inputs()
    copy = deepcopy(args)
    result = study.recover(*args, 40)
    assert result["status"] == "refit"
    assert result["diagnostics"]["terminal_matches"]
    assert result["diagnostics"]["interval"] == "passed"
    assert result["diagnostics"]["optimization_substeps"] == 4
    assert 0 < result["calls"] <= 40
    assert result["spec"]["formula"]["parameters"] == pytest.approx(
        {"a": 1, "b": 2, "c": 0.4}
    )
    assert result["after_nmse"] < 1e-12
    assert result["delta_nmse"] == result["after_nmse"] - result["before_nmse"]
    assert args == copy
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert study.recover(*args, 40) == result


def test_attempts_a_violating_competitor_with_the_same_allowance():
    model, variant, train = _inputs()
    spec = variant["spec"]
    spec["graph"]["sources"]["y"].remove("u")
    spec["formula"]["equations"]["y"] = "a*d+c*v"
    del spec["formula"]["parameters"]["b"]
    r = study.recover(model, variant, train, 40)
    assert 0 < r["calls"] <= 40
    assert r["spec"] and "u" not in r["spec"]["graph"]["sources"]["y"]
    assert r["after_nmse"] < r["before_nmse"]


def test_budget_and_warm_intermediate_distinct_from_settled():
    args = _inputs()
    r = study.recover(*args, 1)
    assert r["status"] == "unresolved" and not r["spec"] and r["calls"] == 1
    p = study.recover(*args, 10)
    assert p["status"] == "partial" and p["spec"] and p["calls"] == 10
    assert not p["diagnostics"]["terminal_matches"]
    assert p["diagnostics"]["interval"] == "passed"


def test_domain_training_and_identity_checks():
    model, variant, train = _inputs()
    args = model, variant, train
    with pytest.raises(ValueError, match="positive solver budget"):
        study.recover(*args, True)
    variant["spec"]["formula"]["parameters"]["a"] = -50
    r = study.recover(*args, 30)
    assert not r["spec"] and r["diagnostics"]["initial_errors"] == ["y domain"]
    model["fit"]["scales"]["y"] += 1
    with pytest.raises(ValueError, match="training scales"):
        study.recover(*args, 30)
    train[-1]["trajectory_id"] = "val_a"
    with pytest.raises(ValueError, match="unique train"):
        study.recover(*args, 30)


def test_domain_failure_on_improvement_blocks_export(monkeypatch):
    monkeypatch.setattr(
        study.guarded_fit,
        "check",
        lambda *_: {"status": "failed", "reasons": ["crossing"]},
    )
    r = study.recover(*_inputs(), 40)
    assert r["delta_nmse"] < 0 and r["spec"] is None
    assert r["diagnostics"]["interval_errors"] == ["crossing"]


def test_failed_derivative_fallback_is_charged(monkeypatch):
    monkeypatch.setattr(
        study.fit_protection.ProtectedSearch,
        "run",
        lambda *_: {"calls": 4, "stop": "numerical_failure"},
    )
    r = study.recover(*_inputs(), 40)
    assert r["calls"] == 4 + r["diagnostics"]["fallback_calls"] <= 40
    assert r["delta_nmse"] < 0
