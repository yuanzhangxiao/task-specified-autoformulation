"""Frozen scalar forecasting, exact input products and constrained gain fitting."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import scalar_input_correction as corr
from tests.test_witness_endpoint_fit import _observed_panel
from tests.test_witness_quadratic_fit import model


def example():
    return model() | {
        "correction": {
            "inputs": ["u", "v"],
            "centers": [1.0, 2.0],
            "direct_gain": 1.5,
            "memory_gain": -2.8,
            "decay": 0.8,
        }
    }


def test_interpolated_product_between_zero_knots_matches_independent_ode():
    fitted = example()
    t = np.array([2.3, 2.45, 3.2, 4.7])
    x = np.array([[2.0, 2.0], [1.0, 3.0], [1.0, 2.0], [2.0, 2.0]])
    assert np.all(np.prod(x - [1, 2], axis=1) == 0)
    initial = 8.25
    state = [initial, 0.0]
    expected = [initial]
    for i, dt in enumerate(np.diff(t)):
        slope = (x[i + 1] - x[i]) / dt

        def rhs(s, state, base=x[i], slope=slope):
            y, z = state
            u, v = base + s * slope
            product = (u - 1) * (v - 2)
            return [
                -0.8 * y + 0.25 * slope[1] + 1.5 * product + z,
                -0.8 * z - 2.8 * product,
            ]

        sol = solve_ivp(rhs, [0, dt], state, method="DOP853", atol=1e-13, rtol=1e-12)
        assert sol.success
        state = sol.y[:, -1]
        expected.append(state[0])
    supplied = dict(zip(["u", "v"], x.T, strict=True))
    forecast = corr.forecast(fitted, t, initial, supplied)
    np.testing.assert_allclose(forecast, expected, atol=2e-11)
    scalar = corr.product.family.scalar.forecast(fitted, t, initial, supplied)
    assert max(abs(forecast - scalar)) > 0.001


@pytest.mark.parametrize("t0,initial", [(0.0, 1.0), (97.3, 12.735)])
def test_scalar_is_exactly_unchanged_on_one_input_histories(t0, initial):
    t = t0 + np.array([0, 0.15, 1.0, 4.5, 7.6])
    fitted = example()
    x = {"u": np.array([1.0, 2.0, 3.0, -1.0, 1.5]), "v": np.full(5, 2.0)}
    scalar = corr.product.family.scalar.forecast(fitted, t, initial, x)
    np.testing.assert_array_equal(corr.forecast(fitted, t, initial, x), scalar)


def synthetic_reversal():
    p = model()
    fitted = example()
    time = np.arange(0, 6.1, 0.25)
    pulse = np.maximum(0, np.minimum(1.0, np.minimum(time, 3.0 - time)))
    rows = []
    for i, (u, v) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        x = {"u": 1.0 + u * pulse, "v": 2.0 + v * pulse}
        y = corr.forecast(fitted, time, 2.0, x)
        rows.append(
            {"id": f"train_{i}", "time": time, "supplied": x, "targets": {"y": y}}
        )
    problem = corr.product.prepare(p, rows, [], [])
    weights = dict(zip(problem.events, ["1", "-1", "-1", "1"], strict=True))
    delta = sum(int(weights[k]) * event.target for k, event in problem.events.items())
    assert delta.max() > 0.1 and delta.min() < -0.1
    bounds = [
        {
            "weights": weights,
            "index": int(i),
            "sign": sign,
            "minimum_change": float(sign * delta[i] / 2),
        }
        for sign, i in [(-1, np.argmin(delta)), (1, np.argmax(delta))]
    ]
    return p, problem, bounds


def test_signed_reversal_recovered_with_scalar_coefficients_frozen():
    parent, problem, bounds = synthetic_reversal()
    panel = _observed_panel(problem)
    result = corr.fit_cell(
        problem,
        0.8,
        ["u", "v"],
        contrast_bounds=bounds,
        endpoints=corr.protected.ep.endpoint_constraints(problem, panel),
        ranges=corr.protected.range_constraints(problem, panel),
    )
    assert result["status"] == "conditional_optimum"
    assert result["train_nmse"] < 1e-13
    assert result["model"]["terms"] == parent["terms"]
    for key in ("direct_gain", "memory_gain"):
        assert result["model"]["correction"][key] == pytest.approx(
            example()["correction"][key], abs=2e-7
        )
    for key in ("endpoint_audit", "range_audit", "quiet_audit", "contrast_audit"):
        assert result[key]["passed"]
    assert all(r["margin_slack"] > 0 for r in result["contrast_audit"]["rows"])


def test_canceled_square_returns_signed_conflict_certificate():
    _, problem, bounds = synthetic_reversal()
    result = corr.fit_cell(problem, 0.8, ["u", "u"], contrast_bounds=bounds)
    assert result["status"] == "conditional_lp_infeasible"
    conflict = result["conflict"]
    assert conflict["status"] == "certified_infeasible"
    assert all(r["row"].startswith("contrast/") for r in conflict["multipliers"])
    for term, decay in [(["v", "z"], 0.8), (["v", "u"], -1.0)]:
        with pytest.raises(ValueError):
            corr.fit_cell(problem, decay, term)
