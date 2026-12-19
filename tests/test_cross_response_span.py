"""Falsification tests for the post-fit gain-only response bound."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest

from scripts.cross_response import audit, controls, span_study
from scripts.cross_response import response_span as span


def test_square_residual_exact_with_dependent_or_no_columns():
    y = np.array([1, 2], float)
    assert span.minimum(y, np.array([[1, 2, 0], [0, 0, 0]])) == Fraction(4, 5)
    assert span.minimum(y, np.zeros((2, 0))) == 1
    # A tiny nonzero column may explain the entire remaining discrepancy.
    assert span.minimum(y, np.array([[1, 0], [0, 1e-30]])) == 0
    with pytest.raises(ValueError):
        span.minimum(y * 0, np.eye(2))
    with pytest.raises(ValueError):
        span.minimum(y, np.zeros((2, span.MAX_COLUMNS + 1)))


@pytest.mark.parametrize("tau,excluded", [(0.0, False), (6.0, True)])
def test_gain_vs_lag_invariant_to_labels_and_units(tau, excluded):
    minima = []
    for alter in (False, True):
        m, rows, _ = controls.fixture(tau, rescale=alter)
        pair = audit.finding(m, rows)["primary"]
        result = span_study.diagnose(m, rows, pair)
        assert result["drivers"] == (["w"] if alter else ["force"])
        assert result["identical"] == (["v"] if alter else ["drift"])
        assert result["measured_error"] > 1.9
        assert len(result["grids"]) == 3
        for r in result["grids"].values():
            assert r["excludes"] is excluded
            assert r["error"] < 1e-10
            assert r["minimum"] > 0.84 if excluded else r["minimum"] < 1e-10
            minima.append(r["minimum"])
    assert np.ptp(minima) < 1e-10


def test_algebraic_expansion_removes_only_unreachable_drivers():
    g = {
        "initializers": {"s": {}, "y": {}},
        "sources": {
            "u1": ["s", "v"],
            "u2": ["u1", "s"],
            "y": ["y", "u2", "w"],
            "s": ["u", "s"],
        },
    }
    assert span.drivers(g, "y", {"u"}) == (["s"], ["v", "w"])
    g["sources"]["s"].append("y")
    with pytest.raises(ValueError, match="Feedback"):
        span.drivers(g, "y", {"u"})
    with pytest.raises(ValueError, match="differential"):
        span.drivers(g, "u2", {"u"})


def test_changed_start_nonlinearity_or_misaligned_interval_refused():
    m, rows, _ = controls.fixture(0.0)
    pair = audit.finding(m, rows)["primary"]
    x = deepcopy(m)
    x["spec"]["formula"]["equations"]["displacement"] = "k*drift+g*force*force"
    with pytest.raises(ValueError, match="affine"):
        span._operator(x)
    assert span_study.diagnose(m, rows, dict(pair, start=0))["status"] == "unresolved"
    chosen = next(r for r in rows if r["trajectory_id"] == pair["on"])
    chosen["targets"]["displacement"][0] += 0.1
    with pytest.raises(ValueError, match="initial"):
        span._system(m, rows, pair)


def test_nonlinear_common_forcing_cancels_but_its_modulation_does_not():
    model, _, _ = controls.fixture(0.0)
    eq = model["spec"]["formula"]["equations"]
    eq["displacement"] = "k*(drift**2+force)"
    _, signals, op = span._operator(model, {"force"})
    assert op[0, 2 + signals.index("force")] == model["fit"]["parameters"]["k"]
    assert op[0, 2 + signals.index("drift")] == 0
    with pytest.raises(ValueError, match="affine"):
        span._operator(model, {"drift"})
    for expression in ["k*(drift**2)*force", "k*force/drift", "k*(force+drift)**2"]:
        eq["displacement"] = expression
        with pytest.raises(ValueError, match="affine"):
            span._operator(model, {"force"})


def test_incompatible_minimum_is_never_accepted(monkeypatch):
    monkeypatch.setattr(
        span,
        "evaluate",
        lambda *args: {
            "eligible_response": True,
            "status": "excluded_on_stored_columns",
        },
    )
    with pytest.raises(ArithmeticError, match="contradicts"):
        span_study.diagnose({}, [], {})
