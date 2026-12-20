"""Public synthetic pulse laws exercise the export graph and its limits."""

import json

import numpy as np
import pytest

from scripts.closed_response import dynamics
from scripts.orion_unified.special import _compact as compile_compact
from scripts.orion_unified.special import describe
from scripts.shape_response import cascade
from tests.test_closed_response_dynamics import law
from tests.test_shape_response_cascade import fixture


def _compact():
    g, p, _ = law()
    return {
        "graph": g,
        "coefficients": dict(
            zip([k for k, *_ in dynamics.names(g)], p.tolist(), strict=True)
        ),
    }


def _protected():
    g, driver, p, *_ = fixture("feedback")
    g["units"] = [-2.0, 4.0]
    fit = {
        "graph": g,
        "coefficients": dict(
            zip([k for k, *_ in cascade.parameters(g)], p.tolist(), strict=True)
        ),
    }
    m = {
        "states": ["a", "b"],
        "targets": ["a", "b"],
        "layout": {
            "inputs": ["push", "auxiliary"],
            "initial": ["a", "b"],
            "covariates": [],
            "auxiliaries": [],
        },
        "signals": ["push", "auxiliary"],
        "A": [[-1.0, 0.4], [0.0, -1.0]],
        "B": [[1.0, 1.0], [2.0, 0.0]],
        "c": [0.0, 0.0],
        "params": {},
        "rules": {},
        "initializers": {
            k: {"mode": "observed_initial", "channel": k} for k in ("a", "b")
        },
    }
    return {
        "affine": m,
        "driver": driver,
        "solution": {"kind": "coupled", "fit": fit, "training_curves": object()},
    }


def test_compact_includes_rise_through_other_rate_and_excludes_inactive_paths():
    m = _compact()
    r = describe("compact", m)
    assert json.loads(json.dumps(r, allow_nan=False)) == r
    graph = r["dependencies"]
    assert {"aux", "w", "p"} <= set(graph["q"])
    assert "@return" in graph["p"]
    assert "f" in graph["@fast0"]
    assert r["initials"]["p"] == "measured_start"
    assert r["initials"]["@return"] == 0.0
    m["coefficients"].update(
        drive0_1=0, rise=0, rise_by_level=0, level=0, quadratic=0, opposition=0
    )
    graph = describe("compact", m)["dependencies"]
    assert graph["q"] == ["q"]
    assert graph["@lag"] == []
    assert "@return" not in graph["p"]


def test_compact_coordinates_give_original_physical_rates():
    m = _compact()
    sys = compile_compact(m)
    g = m["graph"]
    # Evaluate the symbolic RHS independently in measured and normalized units.
    ordered = [*sys.rhs, "f", "aux", "w"]
    ca = sys.ca
    f = ca.Function(
        "rates",
        [ca.vertcat(*(sys.var[k] for k in ordered))],
        [ca.vertcat(*sys.rhs.values())],
    )
    x = np.array([13.0, 2.0, 0.2, 0.1, 0.01, 0.02, 0.3])
    center = np.r_[g["center"], np.zeros(5)]
    scale = np.r_[g["units"], np.ones(5)]
    p = dynamics.vector(g, m["coefficients"])
    expected = scale * dynamics.rhs(g, (x - center) / scale, [2.0, 0.3, -1.0], p) / 4
    np.testing.assert_allclose(np.array(f(np.r_[x, -2.0, 4.0, 8.0])).ravel(), expected)


def test_coupled_neutral_and_increment_blocks_avoid_false_forcings():
    m = _protected()
    r = describe("protected_response", m)
    assert json.loads(json.dumps(r, allow_nan=False)) == r
    graph = r["dependencies"]
    assert graph["a"] == ["@increment0", "@neutral0"]
    assert graph["@neutral0"] == ["@neutral0", "@neutral1", "auxiliary"]
    assert graph["@neutral1"] == ["@neutral1"]
    assert "push" in graph["@fast0"]
    assert "@increment2" in graph["@increment0"]
    assert "training_curves" not in json.dumps(r)
    m["solution"]["fit"]["coefficients"].update(early=0, late=0)
    graph = describe("protected_response", m)["dependencies"]
    assert graph["a"] == ["@neutral0"]
    assert graph["b"] == ["@neutral1"]


def test_parallel_transfer_cancels_self_response():
    m = _protected()
    m["solution"] = {
        "kind": "parallel",
        "fit": {
            "terms": [[2.0, 1.0, 0.0]],
            "gain": False,
            "scales": {"a": 1.0, "b": 0.5},
            "coefficients": [1.0, 0.0],
        },
    }
    r = describe("protected_response", m)
    graph = r["dependencies"]
    assert graph["a"] == ["@converted0", "@neutral0"]
    assert graph["b"] == ["@neutral1"]
    assert graph["@transfer0"] == []
    assert graph["@amount"] == ["push"]


def test_bad_pulse_bindings_rejected():
    with pytest.raises(ValueError):
        describe("unsupported", {})
    m = _compact()
    m["graph"]["layout"]["inputs"].append("@return")
    with pytest.raises(ValueError):
        describe("compact", m)
    m = _compact()
    m["coefficients"]["late"] = float("nan")
    with pytest.raises(ValueError):
        describe("compact", m)
    m = _protected()
    m["affine"]["muted_only"] = "auxiliary"
    with pytest.raises(ValueError):
        describe("protected_response", m)
    m = _protected()
    m["solution"]["kind"] = "unknown"
    with pytest.raises(ValueError):
        describe("protected_response", m)
