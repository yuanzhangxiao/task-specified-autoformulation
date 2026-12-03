"""Check restricted proposal fitting, observed-initial handling and free rollouts."""

import numpy as np
import pytest

pytest.importorskip("casadi")
from autoformalism.expressions.diagnostics import ModelValidationError
from autoformalism.research.explicit_proposal_forecast import ExplicitForecast, fit


def _model():
    return {
        "states": {
            "T": {"rhs": "z", "initial": "T0"},
            "z": {"rhs": "-z", "initial": "amplitude"},
        },
        "algebraic": {"temperature": "2*T/2"},
        "target": "temperature",
        "parameters": {"amplitude": {"start": 1.0, "bounds": [0, 6]}},
    }


def test_latent_initial_shared_across_events_and_fitting():
    time = np.linspace(0, 3, 31)
    inputs = {
        str(i): {"time": time, "supplied": {}, "initial": i + 4.0} for i in (0, 1)
    }
    expected = {k: e["initial"] + 2.5 * (-np.expm1(-time)) for k, e in inputs.items()}
    model = ExplicitForecast(_model(), ["dummy"])
    for e in inputs.values():
        e["supplied"]["dummy"] = np.ones_like(time)
    pred, jac, n = model.panel(inputs)
    assert n == [31, 31]
    np.testing.assert_allclose(
        np.ravel(pred([2.5])), np.concatenate(list(expected.values())), atol=1e-8
    )
    np.testing.assert_allclose(
        np.ravel(jac([2.5])), np.tile(-np.expm1(-time), 2), atol=1e-8
    )
    fitted = fit(model, inputs, expected)
    assert fitted["parameters"][0] == pytest.approx(2.5, abs=1e-6)


def test_disallow_undeclared_future_and_unsafe_functions():
    for text in ("C", "Tfuture", "__import__('os')"):
        m = _model()
        m["states"]["T"]["rhs"] = text
        with pytest.raises((ValueError, ModelValidationError)):
            ExplicitForecast(m, ["Tf"])
    m = _model()
    m["algebraic"] = {"a": "b", "b": "a"}
    with pytest.raises(ValueError, match="Cyclic"):
        ExplicitForecast(m, ["Tf"])


def test_positive_latent_cannot_cross_zero_unnoticed():
    model = _model()
    model["states"]["z"] = {"rhs": "-2", "initial": "1", "domain": "nonnegative"}
    inputs = {
        "e": {
            "time": [0.0, 0.25, 1.0],
            "supplied": {"u": [0.0, 0.0, 0.0]},
            "initial": 300.0,
        }
    }
    pred, _, _ = ExplicitForecast(model, ["u"]).panel(inputs)
    y = np.asarray(pred([1.0])).ravel()
    assert np.isfinite(y[:2]).all()
    assert np.isnan(y[-1])


def test_dedicated_initial_value_symbols_stay_fixed_during_forecasting():
    model = {
        "states": {"T": {"rhs": "u0 - T0", "initial": "T0"}},
        "algebraic": {},
        "target": "T",
        "parameters": {},
    }
    inputs = {"e": {"time": [0, 1, 2], "supplied": {"u": [2, 10, 30]}, "initial": 1}}
    pred, _, _ = ExplicitForecast(model, ["u"]).panel(inputs)
    np.testing.assert_allclose(np.asarray(pred([])).ravel(), [1, 2, 3])
