"""Checks for the extra continuous product increment in a one-memory forecast."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.research import intervention_input_routes as route
from tests.test_witness_endpoint_fit import _observed_panel
from tests.test_witness_memory_product import pulse_case


@pytest.mark.parametrize("args", [["u", "v"], ["u", "u"]])
@pytest.mark.parametrize("a", [0.0, -0.83, 0.15])
def test_increment_matches_coordinate_ode_with_nonzero_initial_product(args, a):
    m, _, _ = pulse_case()
    m["terms"] = [m["terms"][0] | {"coefficient": a}, *m["terms"][1:]]
    t = np.array([1.3, 1.38, 2.5, 3.2, 3.89])
    names = m["names"]
    x = np.array([[1.0, 3.0], [-1.1, 0.5], [1.0, -1.3], [2.1, 1.0], [3.0, 0.0]])
    signals = dict(zip(names, x.T, strict=True))
    term = {
        "inputs": args,
        "centers": [0.2, -0.4],
        "coefficient": -1.21,
        "route": "increment",
    }
    ij = [names.index(key) for key in args]

    def shift(row):
        return term["coefficient"] * np.prod(row[ij] - term["centers"])

    state = [11.0 - shift(x[0]), m["latent_initial"]]
    observed = [11.0]
    for k, h in enumerate(np.diff(t)):
        slope = (x[k + 1] - x[k]) / h

        def rhs(s, state, slope=slope, start=x[k]):
            z, memory = state
            row = start + s * slope
            u, v = row
            return [
                a * (z + shift(row)) + 0.25 * slope[1] + memory + 1.5 * u * v,
                -m["decay"] * memory
                + m["gain"] * (v - m["input_centers"][0])
                - 2.8 * u * v,
            ]

        ref = solve_ivp(rhs, (0, h), state, method="DOP853", rtol=1e-12, atol=1e-13)
        assert ref.success
        state = ref.y[:, -1]
        observed.append(state[0] + shift(x[k + 1]))
    curve = route.forecast(m | {"added_input_product": term}, t, 11.0, signals)
    np.testing.assert_allclose(curve, observed, rtol=1e-11, atol=1e-10)
    assert curve[0] == 11.0
    np.testing.assert_array_equal(
        route.forecast(m, t, 11.0, signals),
        route.forecast(
            m | {"added_input_product": term | {"coefficient": 0.0}}, t, 11.0, signals
        ),
    )


@pytest.mark.parametrize("path", route.ROUTES)
def test_joint_refit_recovers_gain_and_preserves_observed_contrast(path):
    m, rows, first = pulse_case()
    extra = {"inputs": ["u", "u"], "centers": [0.0, 0.0]}
    m["added_input_product"] = extra | {"coefficient": -1.4, "route": path}
    for r in rows:
        t, x = r["time"], r["supplied"]
        old = route.product.forecast(m, t, 2.0, x)
        y = route.forecast(m, t, 2.0, x)
        np.testing.assert_allclose(
            y, old - 1.4 * route.unit_response(t, x, m["names"], extra, -0.8, 0.8, path)
        )
        r["targets"]["y"] = y
    p = route.product.prepare(m, rows, [], [], driver="v")
    panel = _observed_panel(p)
    w = {r["id"]: str(s) for r, s in zip(rows, [1, -1, -1, 1], strict=True)}
    c = sum(int(w[r["id"]]) * r["targets"]["y"] for r in rows)
    limits = [
        {
            "weights": w,
            "index": int(i),
            "sign": s,
            "minimum_change": float(s * c[i]) / 2,
        }
        for i, s in [(c.argmax(), 1), (c.argmin(), -1)]
    ]
    fit = route.fit_cell(
        p,
        -0.8,
        0.8,
        first,
        extra,
        route=path,
        endpoints=route.protected.ep.endpoint_constraints(p, panel),
        ranges=route.protected.range_constraints(p, panel),
        contrast_bounds=limits,
    )
    assert fit["status"] == "conditional_optimum"
    assert fit["train_nmse"] < 1e-18
    assert fit["model"]["added_input_product"]["coefficient"] == pytest.approx(
        -1.4, abs=1e-8
    )
    assert all(
        fit[key]["passed"]
        for key in ("endpoint_audit", "contrast_audit", "range_audit")
    )


def test_increment_derivative_contrast_does_not_use_input_levels_as_increments():
    m, rows, first = pulse_case()
    for r in rows:
        r["supplied"]["u"][:] = 2.0
    p = route.product.prepare(m, rows, [], [], driver="v")
    weights = {r["id"]: w for r, w in zip(rows, ["1", "-1", "-1", "1"], strict=True)}
    c = sum(int(weights[r["id"]]) * r["targets"]["y"] for r in rows)
    i = int(c.argmax())
    fit = route.fit_cell(
        p,
        -0.8,
        0.8,
        first["inputs"],
        ["u", "u"],
        route="increment",
        contrast_bounds=[
            {
                "weights": weights,
                "index": i,
                "sign": 1,
                "minimum_change": float(c[i]) / 2,
            }
        ],
    )
    assert fit["status"] == "conditional_lp_infeasible"
    for pair in [["u", "absent"], ["v", "u"]]:
        with pytest.raises(ValueError):
            route.fit_cell(p, -0.8, 0.8, first["inputs"], pair, route="increment")


def test_squared_increment_alone_can_reverse_an_exactly_canceling_affine_contrast():
    m, base, first = pulse_case()
    t, pulse = base[-1]["time"], base[-1]["supplied"]["u"]
    m["input_centers"] = [0.0]
    extra = {"inputs": ["u", "u"], "centers": [0.0, 0.0]}
    m["added_input_product"] = extra | {"coefficient": 2.0, "route": "increment"}
    rows = []
    for i, w in enumerate((0.0, 1.0, 2.0)):
        signals = {"u": w * pulse, "v": np.zeros_like(pulse)}
        rows.append(
            {
                "id": f"train_{i}",
                "time": t,
                "supplied": signals,
                "targets": {"y": route.forecast(m, t, 2.0, signals)},
            }
        )
    weights = {r["id"]: w for r, w in zip(rows, ["1", "-2", "1"], strict=True)}
    contrast = sum(float(weights[r["id"]]) * r["targets"]["y"] for r in rows)
    bounds = [
        {
            "weights": weights,
            "index": int(i),
            "sign": s,
            "minimum_change": s * float(contrast[i]) * 0.9,
        }
        for i, s in [(contrast.argmax(), 1), (contrast.argmin(), -1)]
    ]
    p = route.product.prepare(m, rows, [], [], driver="v")
    assert route.product._validate_bounds(p, bounds) == [True, True]
    for bound in bounds:
        pred = route._weighted_increment(p, extra, bound, -0.8, 0.8)
        assert 2 * pred == pytest.approx(contrast[bound["index"]], abs=1e-12)
    fit = route.fit_cell(
        p, -0.8, 0.8, first, extra, route="increment", contrast_bounds=bounds
    )
    assert fit["contrast_audit"]["passed"] and fit["train_nmse"] < 1e-18
