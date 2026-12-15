"""Conditional direction checks with generic channel names."""

from copy import deepcopy

import pytest

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import readout_direction as audit
from autoformalism.research import staged_fitted_direction as frozen
from autoformalism.research.staged_fit_search import Search
from autoformalism.staged_topology import content_hash

pytest.importorskip("casadi")


def engine(
    readout="b*left*(1+stock/2+supply)", *, names=("left",), driver="motor", draw=1
):
    """Generated stock disagrees with observations after the initial knot."""
    equations = {
        "motor": "external",
        "stock": "-drain",
        "left": f"0.5*({driver}-left)",
        "right": f"0.25*({driver}-right)",
        "out": readout,
    }
    parser = RestrictedParser()
    graph = {
        "variable_types": {
            k: "differential" if k != "out" else "algebraic" for k in equations
        },
        "sources": {
            k: sorted(parser.parse(v, location=k).symbols - {"b"})
            for k, v in equations.items()
        },
        "initializers": {
            "motor": {"mode": "observed_initial", "channel": "motor"},
            "stock": {"mode": "observed_initial", "channel": "stock"},
            "left": {"mode": "value", "scope": "shared_training"},
            "right": {"mode": "value", "scope": "shared_training"},
        },
    }
    spec = {
        "graph": graph,
        "formula": {
            "equations": equations,
            "initializers": {"left": "0", "right": "0"},
            "parameters": {"b": 1.0},
        },
        "evidence": {
            "assignments": [{"requirement_id": "rule", "memory_states": list(names)}]
        },
    }
    rule = {
        "id": "rule",
        "kind": "delayed_action",
        "driver": driver,
        "target": "out",
        "readout": "output",
        "expected_sign": 1,
        "public_requirement": "Delayed regulation of the readout",
        "interpretation": "Positive local response",
        "sign_basis": "Positive delayed action",
    }
    row = {
        "trajectory_id": "train_001",
        "time": [0, 1, 2],
        "targets": {"motor": [2, 4, 6], "stock": [4, 100, 120], "out": [1, 5, 9]},
        "inputs": {"external": [1, 2, 3], "drain": [draw] * 3},
        "auxiliaries": {"supply": [2, 3, 1]},
        "covariates": {},
    }
    return Search(
        {"directions": [rule]}, spec, [row], {"unused_inputs": [], "fixed": {}}, 1
    )


def test_affine_uses_fitted_values_generated_states_and_supplied_signals():
    e = engine()
    unchanged = deepcopy(e.spec)
    p = {"b": 2.0}
    result = audit.check(e, p, "motor", "out", ["left"])
    assert result["status"] == "pass"
    assert result["terms_by_memory"] == {
        "left": {"constant": 1, "weights": {"stock": 0.5, "supply": 1}}
    }
    assert result["signal_minima"] == {"stock": 2.0, "supply": 1.0}
    assert result["samples"] == 3
    assert result["min_scaled_gain"] == pytest.approx(1.5)
    assert result["max_scaled_gain"] == pytest.approx(2.75)
    assert e.spec == unchanged and p == {"b": 2.0}
    # The supplementary result must leave the frozen audit unresolved.
    fit = {
        "parameters": p,
        "status": "fitted",
        "graph_sha256": content_hash(e.graph),
        "formula_sha256": content_hash(e.formula),
    }
    original = frozen.audit_staged_directions(
        e.graph,
        e.formula,
        fit,
        e.train,
        e.contract["directions"],
        e.spec["evidence"]["assignments"],
    )
    assert original["findings"][0]["status"] == "unresolved"


@pytest.mark.parametrize("driver,scale", [("motor", 0.5), ("external", 0.25)])
def test_parallel_memories_and_constant_gain(driver, scale):
    e = engine("b*left+2*right", names=("left", "right"), driver=driver)
    result = audit.check(e, {"b": 2.0}, driver, "out", ["right", "left"])
    assert result["status"] == "pass"
    assert result["conditional_on_nonnegative"] == []
    assert result["min_scaled_gain"] == pytest.approx(1.5 * scale)
    assert result["max_scaled_gain"] == result["min_scaled_gain"]


@pytest.mark.parametrize(
    "readout,names,reason",
    [
        ("motor+b*left", ["left"], "Direct"),
        ("right+b*left", ["left"], "Competing"),
        ("b*left-right", ["left", "right"], "nonpositive"),
        ("b*left", ["left", "right"], "nonpositive"),
        ("b*left*(stock-supply)", ["left"], "Unsupported"),
        ("b*left*stock*supply", ["left"], "Unsupported"),
        ("b*left*abs(stock)", ["left"], "Unsupported"),
        ("b*left/(1+stock)", ["left"], "Unsupported"),
    ],
)
def test_sampled_signs_cannot_certify_unsupported_paths(readout, names, reason):
    result = audit.check(engine(readout, names=names), {"b": 2}, "motor", "out", names)
    assert result["status"] == "unresolved" and reason in result["reason"]


def test_negative_factor_and_weak_gain_even_when_other_knots_are_positive():
    # All sampled total gains remain positive but a precondition fails at t=2.
    negative = audit.check(engine(draw=3), {"b": 2}, "motor", "out", ["left"])
    assert negative["min_scaled_gain"] > 0 and negative["signal_minima"]["stock"] < 0
    assert negative["status"] == "unresolved"
    tiny = audit.check(engine(), {"b": 1e-17}, "motor", "out", ["left"])
    assert tiny["status"] == "unresolved" and "threshold" in tiny["reason"]


@pytest.mark.parametrize("names", [[], ["motor"], ["right"], ["left", "left"]])
def test_assignment_cannot_be_rewritten(names):
    assert (
        audit.check(engine(), {"b": 2}, "motor", "out", names)["status"] == "unresolved"
    )


@pytest.mark.parametrize("p", [{}, {"b": float("nan")}, {"b": True}, {"b": 2, "k": 3}])
def test_missing_or_invalid_parameters(p):
    assert audit.check(engine(), p, "motor", "out", ["left"])["status"] == "unresolved"


def test_only_supported_training_claims():
    e = engine()
    e.train[0]["trajectory_id"] = "validation_001"
    assert audit.check(e, {"b": 2}, "motor", "out", ["left"])["status"] == "unresolved"
    e = engine()
    e.contract["directions"][0]["expected_sign"] = -1
    assert audit.check(e, {"b": 2}, "motor", "out", ["left"])["status"] == "unresolved"
