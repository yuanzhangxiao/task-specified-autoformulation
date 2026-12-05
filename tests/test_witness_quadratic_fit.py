"""Matched fixed-rate controls, original ODE replay and input interpolation."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import witness_quadratic_fit as fit
from tests.test_constrained_memory_fit import example
from tests.test_quiet_memory_fit import generated_case


def model(driver=None):
    return {
        "target": "y",
        "names": ["u", "v"],
        "terms": [
            {"kind": "level", "channels": ["y"], "coefficient": -0.8},
            {"kind": "increment", "channels": ["v"], "coefficient": 0.25},
        ],
        "kind": "lag" if driver else "scalar",
        "drivers": [driver] if driver else [],
        "input_centers": [0.0] if driver else [],
        **({"gain": 1.2, "latent_initial": 0.4, "decay": 0.8} if driver else {}),
    }


@pytest.mark.parametrize("driver", [None, "v"])
@pytest.mark.parametrize("pair", [["u", "u"], ["u", "v"]])
def test_original_ode_with_continuous_products_and_increment(driver, pair):
    t = np.array([0.0, 0.3, 1.1, 1.5, 2.8])
    x = np.array([[1.0, -1.0], [-2, 1.0], [2.0, 4.0], [0.0, -0.2], [1.1, -2.0]])
    m = model(driver)
    m["quadratic"] = {"inputs": pair, "centers": [0.5, -0.2], "coefficient": 1.1}
    indices = [m["names"].index(n) for n in pair]
    state = [2.0, 0.4]
    targets = [state[0]]
    for i, dt in enumerate(np.diff(t)):
        slope = (x[i + 1] - x[i]) / dt

        def rhs(s, v, left=x[i], slope=slope):
            u = left + s * slope
            p = (u[indices[0]] - 0.5) * (u[indices[1]] + 0.2)
            target = -0.8 * v[0] + 0.25 * slope[1] + 1.1 * p
            return [target + (v[1] if driver else 0.0), 1.2 * u[1] - 0.8 * v[1]]

        out = solve_ivp(rhs, (0.0, dt), state, method="DOP853", rtol=1e-12, atol=1e-12)
        assert out.success
        state = out.y[:, -1]
        targets.append(state[0])
    answer = fit.forecast(m, t, 2.0, dict(zip(m["names"], x.T, strict=True)))
    np.testing.assert_allclose(answer, targets, atol=5e-12, rtol=5e-12)


@pytest.mark.parametrize("driver", [None, "v"])
def test_known_cross_term_is_recovered_at_the_same_rate_as_linear_control(driver):
    t = np.arange(9) / 2
    m = model(driver)
    s = {"inputs": ["u", "v"], "centers": [0.0, 0.0]}
    m["quadratic"] = s | {"coefficient": 2.3}
    rows = []
    for i, scale in enumerate([0.3, 1.0, -0.8]):
        u = {
            "u": scale * np.array([0, 1, 0, 0, -1, 2, 0, 0, 1.0]),
            "v": scale * np.array([0, -1, 1, 0, 1, 1, -1, 0, 0.0]),
        }
        rows.append(
            {
                "id": f"train_{i}",
                "time": t,
                "targets": {"y": fit.forecast(m, t, float(i), u)},
                "supplied": u,
            }
        )
    # Use exactly the fitting-only mean as the lag input center in the data.
    if driver:
        m["input_centers"] = [
            np.mean(np.concatenate([r["supplied"][driver] for r in rows]))
        ]
        for i, row in enumerate(rows):
            row["targets"]["y"] = fit.forecast(m, t, float(i), row["supplied"])
    p = fit.prepare(m, rows, [], [], driver=driver)
    decay = 0.8 if driver else None
    child = fit.fit_cell(p, -0.8, decay, pair=s)
    old = fit.fit_cell(p, -0.8, decay)
    assert child["status"] == "unconstrained_optimum"
    assert not child["audit"]["applicable"]
    assert child["train_nmse"] < 1e-25 and old["train_nmse"] > 1e-3
    assert child["model"]["quadratic"]["coefficient"] == pytest.approx(2.3, abs=1e-12)
    np.testing.assert_allclose(
        fit.forecast(child["model"], t, 0.0, rows[0]["supplied"]),
        rows[0]["targets"]["y"],
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="centers differ"):
        fit.fit_cell(p, -0.8, decay, s | {"centers": [1.0, 0.0]})
    with pytest.raises(ValueError, match="declared exogenous"):
        fit.fit_cell(p, -0.8, decay, ["y", "u"])
    with pytest.raises(ValueError, match="valid optional lag"):
        fit.fit_cell(p, -0.8, None if driver else 1.0, s)
    with pytest.raises(ValueError, match="unique train_"):
        fit.prepare(m, [rows[0] | {"id": "val_000"}], [], [])


def test_hard_quiet_and_turn_constraints_preserved_with_square():
    args, quiet = generated_case()
    m, events, turns = args[:3]
    rows = [
        {
            "id": k,
            "supplied": {"u": e.signals[:, 0]},
            "targets": {"y": e.target},
            "time": e.time,
        }
        for k, e in events.items()
    ]
    p = fit.prepare(m, rows, turns, quiet, driver="u")
    for pair in (None, ["u", "u"]):
        result = fit.fit_cell(p, -0.8, 0.5, pair)
        assert result["train_nmse"] < 1e-15
        assert result["quiet_audit"]["passed"] and result["audit"]["passed"]
    p = fit.prepare(m, rows, turns, quiet)
    assert fit.fit_cell(p, -0.8, None, ["u", "u"])["status"] in {
        "conditional_lp_infeasible",
        "unresolved",
    }


def test_zero_free_parameters_in_scalar_control_and_infeasible_rate():
    m, rows, turns = example()
    p = fit.prepare(m, rows, turns, [])
    result = fit.fit_cell(p, -0.5, None)
    assert result["status"] == "fixed_forecast_infeasible"
    p = fit.prepare(m, rows, [], [])
    assert fit.fit_cell(p, -0.5, None)["status"] == "fixed_forecast"
    p = fit.prepare(
        m | {"terms": [{"kind": "constant", "channels": [], "coefficient": 0}]},
        rows,
        [],
        [],
    )
    assert fit.fit_cell(p, 0.5, None)["status"] == "unresolved"
