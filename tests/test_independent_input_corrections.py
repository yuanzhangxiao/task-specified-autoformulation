"""Check independent correction gains, interpolation, protections and contrast rows."""

from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import independent_input_corrections as fit
from tests.test_scalar_input_correction import synthetic_reversal
from tests.test_witness_endpoint_fit import _observed_panel
from tests.test_witness_quadratic_fit import model

SPECS = [
    {"inputs": ["u", "v"], "centers": [1.0, 2.0]},
    {"inputs": ["v"], "centers": [2.0]},
    {"inputs": ["v", "v"], "centers": [2.0, 2.0]},
]
GAINS = [[1.5, -2.8], [-1.1, 2.5], [0.6, -0.9]]


def example():
    return model() | {
        "corrections": [
            spec | {"direct_gain": a, "memory_gain": b}
            for spec, (a, b) in zip(SPECS, GAINS, strict=True)
        ],
        "decay": 0.8,
    }


def test_corrected_model_matches_ode_with_changing_input_levels_and_products():
    m = example()
    time = np.array([2.0, 2.5, 3.4, 4.1, 6.7])
    signals = np.array([[1.0, 2.0], [1.4, 2.0], [1.0, 1.6], [0.8, 2.5], [1.2, 2.3]])
    state = np.array([2.3, 0.0])
    expected = [state[0]]
    for i, dt in enumerate(np.diff(time)):
        slope = (signals[i + 1] - signals[i]) / dt

        def rhs(t, state, x=signals[i], slope=slope):
            u, v = x + slope * t - [1, 2]
            f = np.array([u * v, v, v**2])
            a, b = f @ GAINS
            y, z = state
            return [-0.8 * y + 0.25 * slope[1] + a + z, -0.8 * z + b]

        sol = solve_ivp(rhs, [0, dt], state, method="DOP853", atol=1e-13, rtol=1e-12)
        assert sol.success
        state = sol.y[:, -1]
        expected.append(state[0])
    supplied = dict(zip(m["names"], signals.T, strict=True))
    y = fit.forecast(m, time, expected[0], supplied)
    np.testing.assert_allclose(y, expected, atol=2e-11, rtol=0)
    supplied["v"] = np.full_like(time, 2.0)
    y = fit.forecast(m, time + 5, 22.4, supplied)
    np.testing.assert_array_equal(
        y, fit.product.family.scalar.forecast(m, time + 5, 22.4, supplied)
    )


def test_shared_memory_recovers_six_independent_gains_from_supplied_trajectories():
    m = example()
    t = np.arange(0, 6.1, 0.25)
    pulse = np.maximum(0, np.minimum(1, np.minimum(t, 3 - t)))
    rows = []
    for i, (du, dv) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1), (0, -2), (-1, 1))):
        x = {"u": 1 + du * pulse, "v": 2 + dv * pulse}
        y = fit.forecast(m, t, 0.0, x)
        rows.append({"id": f"train_{i}", "supplied": x, "time": t, "targets": {"y": y}})
    parent = model()
    problem = fit.product.prepare(parent, rows, [], [])
    panel = _observed_panel(problem)
    bounds = []
    for weights in (
        {"train_0": "1", "train_1": "-1", "train_2": "-1", "train_3": "1"},
        {"train_1": "-1/3", "train_4": "2/3"},
    ):
        delta = sum(
            float(Fraction(w)) * problem.events[k].target for k, w in weights.items()
        )
        for i in [delta.argmax(), delta.argmin()]:
            if abs(delta[i]) > 0.01:
                bounds.append(
                    {
                        "index": int(i),
                        "weights": weights,
                        "sign": int(np.sign(delta[i])),
                        "minimum_change": 0.9 * abs(float(delta[i])),
                    }
                )
    result = fit.fit_cell(
        problem,
        0.8,
        SPECS,
        endpoints=fit.protected.ep.endpoint_constraints(problem, panel),
        ranges=fit.protected.range_constraints(problem, panel),
        contrast_bounds=bounds,
    )
    assert result["status"] == "conditional_optimum" and result["train_nmse"] < 1e-10
    assert result["model"]["terms"] == parent["terms"]
    np.testing.assert_allclose(
        [[r["direct_gain"], r["memory_gain"]] for r in result["model"]["corrections"]],
        GAINS,
        atol=1e-5,
    )
    assert all(
        result[k]["passed"] for k in ("range_audit", "endpoint_audit", "contrast_audit")
    )
    assert all(row["margin_slack"] > 0 for row in result["contrast_audit"]["rows"])


def test_excluding_cross_product_returns_certified_infeasible_and_bad_inputs_fail():
    _, problem, bounds = synthetic_reversal()
    no_interaction = SPECS[1:]
    out = fit.fit_cell(problem, 0.7, no_interaction, contrast_bounds=bounds)
    assert out["status"] == "conditional_lp_infeasible"
    assert out["conflict"]["status"] == "certified_infeasible"
    assert all(m["row"].startswith("contrast/") for m in out["conflict"]["multipliers"])
    invalid = [
        [],
        [SPECS[1], SPECS[1]],
        [{"inputs": ["w"], "centers": [1]}],
        [{"inputs": ["v"], "centers": [0]}],
    ]
    for terms in invalid:
        with pytest.raises(ValueError):
            fit.fit_cell(problem, 0.8, terms)


def test_every_signed_contrast_column_reproduces_weighted_event_forecasts():
    _, p, bounds = synthetic_reversal()
    weights = {"train_0": "1/7", "train_1": "-1/3", "train_3": "1/2"}
    index = 7
    delta = sum(
        float(Fraction(w)) * p.events[k].target[index] for k, w in weights.items()
    )
    bounds.append(
        {
            "weights": weights,
            "index": index,
            "sign": int(np.sign(delta)),
            "minimum_change": abs(delta) / 2,
        }
    )
    canceled = fit.product._validate_bounds(p, bounds)
    assert canceled == [True, True, False]
    design, offset, _, _ = fit._design(p, SPECS, 0.8)
    rows, thresholds = fit._constraints(
        p, SPECS, 0.8, [], bounds, design, offset, canceled
    )
    for i, rule in enumerate(bounds):

        def weighted(values, rule=rule):
            return rule["sign"] * sum(
                float(Fraction(w)) * values[k][rule["index"]]
                for k, w in rule["weights"].items()
            )

        np.testing.assert_allclose(rows[i], weighted(design), atol=2e-14, rtol=1e-12)
        assert thresholds[i] == pytest.approx(
            rule["minimum_change"] - weighted(offset), abs=2e-14
        )
    np.testing.assert_array_equal(rows[:2, 2:], 0.0)
    assert np.all(abs(rows[-1]) > 1e-3)
