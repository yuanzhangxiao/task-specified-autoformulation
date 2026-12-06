"""One-coefficient input revisions, continuous forcing and original ODE checks."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import witness_input_revision as ext
from tests.test_witness_endpoint_fit import _observed_panel
from tests.test_witness_memory_product import pulse_case


@pytest.mark.parametrize("route", ["direct", "memory"])
def test_additional_product_matches_whole_ode_integration(route):
    m, _, _ = pulse_case()
    m.update(
        added_input_product={
            "inputs": ["v", "v"],
            "centers": [0.0, 0.0],
            "route": route,
            "coefficient": 2.0,
        }
    )
    t = np.array([0.0, 0.1, 0.9, 1.33, 2.78])
    u, v = np.array([1.0, -1.0, 1.5, 2.0, 0.0]), np.array([0.0, -1.0, 1.0, 0.0, 1.0])
    whole = [2.0]
    state = [whole[0], m["latent_initial"]]
    for i, h in enumerate(np.diff(t)):
        slopes = np.diff(u)[i] / h, np.diff(v)[i] / h

        def rhs(s, state, i=i, slopes=slopes):
            left, right = u[i] + slopes[0] * s, v[i] + slopes[1] * s
            target, latent = state
            base = -0.8 * target + 0.25 * slopes[1] + latent + 1.5 * left * right
            memory = (
                -0.8 * latent
                + m["gain"] * (right - m["input_centers"][0])
                - 2.8 * left * right
            )
            square = 2.0 * right**2
            return [
                base + (square if route == "direct" else 0.0),
                memory + (square if route == "memory" else 0.0),
            ]

        sol = solve_ivp(rhs, [0, h], state, method="DOP853", atol=1e-13, rtol=1e-12)
        assert sol.success
        state = sol.y[:, -1]
        whole.append(state[0])
    actual = ext.forecast(m, t, 2.0, {"u": u, "v": v})
    np.testing.assert_allclose(actual, whole, atol=1e-10, rtol=1e-11)


@pytest.mark.parametrize("route", ["direct", "memory"])
def test_recover_addition_preserving_reversal_endpoints_and_ranges(route):
    m, rows, first = pulse_case()
    original = [r["targets"]["y"].copy() for r in rows]
    m["added_input_product"] = {
        "inputs": ["u", "u"],
        "centers": [0.0, 0.0],
        "coefficient": -1.2,
        "route": route,
    }
    for row, base in zip(rows, original, strict=True):
        row["targets"]["y"] = ext.forecast(m, row["time"], base[0], row["supplied"])
    weights = {r["id"]: str(s) for r, s in zip(rows, [1, -1, -1, 1], strict=True)}
    y = sum(int(weights[r["id"]]) * r["targets"]["y"] for r in rows)
    bounds = [
        {
            "weights": weights,
            "index": int(i),
            "sign": s,
            "minimum_change": s * float(y[i]) / 2,
        }
        for i, s in [(y.argmax(), 1), (y.argmin(), -1)]
    ]
    p = ext.product.prepare(m, rows, [], [], driver="v")
    panel = _observed_panel(p)
    kwargs = {
        "endpoints": ext.protected.ep.endpoint_constraints(p, panel),
        "ranges": ext.protected.range_constraints(p, panel),
        "contrast_bounds": bounds,
    }
    fit = ext.fit_cell(p, -0.8, 0.8, first, ["u", "u"], route=route, **kwargs)
    assert fit["status"] == "conditional_optimum" and fit["train_nmse"] < 1e-17
    assert fit["model"]["added_input_product"]["coefficient"] == pytest.approx(
        -1.2, abs=1e-8
    )
    assert all(
        fit[k]["passed"] for k in ["contrast_audit", "range_audit", "endpoint_audit"]
    )
    zero = m | {"added_input_product": m["added_input_product"] | {"coefficient": 0.0}}
    for r, before in zip(rows, original, strict=True):
        np.testing.assert_allclose(
            ext.forecast(zero, r["time"], before[0], r["supplied"]), before
        )


def test_reject_invalid_edit_and_out_of_panel_evidence():
    m, rows, first = pulse_case()
    p = ext.product.prepare(m, rows, [], [], driver="v")
    for extra, route in [
        (["v", "u"], "direct"),
        (["u", "u"], "side"),
        (["z", "u"], "direct"),
    ]:
        with pytest.raises(ValueError):
            ext.fit_cell(p, -0.8, 0.8, first, extra, route=route)
    with pytest.raises(ValueError, match="contrast"):
        ext.fit_cell(
            p,
            -0.8,
            0.8,
            first,
            ["v", "v"],
            contrast_bounds=[
                {
                    "weights": {"val_001": "1"},
                    "index": 0,
                    "sign": 1,
                    "minimum_change": 1.0,
                }
            ],
        )


def test_added_product_alone_can_break_an_affine_contrast():
    m, examples, first = pulse_case()
    pulse = examples[-1]["supplied"]["u"]
    m["input_centers"] = [0.0]
    m["added_input_product"] = {
        "inputs": ["u", "u"],
        "centers": [0, 0],
        "route": "direct",
        "coefficient": 2.0,
    }
    rows = []
    for i in range(3):
        inp = {"u": i * pulse, "v": np.zeros_like(pulse)}
        t = examples[i]["time"]
        rows.append(
            {
                "id": f"train_{i}",
                "supplied": inp,
                "time": t,
                "targets": {"y": ext.forecast(m, t, 2.0, inp)},
            }
        )
    weights = {r["id"]: w for r, w in zip(rows, ["1", "-2", "1"], strict=True)}
    y = sum(float(weights[r["id"]]) * r["targets"]["y"] for r in rows)
    i = int(np.argmax(y))
    assert y[i] > 0.5
    bounds = [{"weights": weights, "index": i, "sign": 1, "minimum_change": y[i] * 0.9}]
    p = ext.product.prepare(m, rows, [], [], driver="v")
    assert ext.product._validate_bounds(p, bounds) == [True]
    # v is identically zero, so the old product u*v vanishes. Data still
    # force a nonzero weighted response, supplied exclusively by the new u².
    old = ext.product.fit_cell(p, -0.8, 0.8, first, contrast_bounds=bounds)
    assert old["status"] == "conditional_lp_infeasible"
    fit = ext.fit_cell(p, -0.8, 0.8, first, ["u", "u"], contrast_bounds=bounds)
    assert fit["contrast_audit"]["passed"] and fit["train_nmse"] < 1e-18
