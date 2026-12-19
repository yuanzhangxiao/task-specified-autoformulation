"""Independent ODE, interpolation and profiled error checks."""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts import nonlinear_response as response


def example():
    rng = np.random.default_rng(423)
    t = [0, 0.23, 0.7, 0.81, 1]
    return [
        {
            "time": t,
            "targets": {"y": (rng.normal(size=5) + 3).tolist()},
            "inputs": {"u": rng.normal(size=5).tolist()},
            "trajectory_id": f"train_{i}",
            "covariates": {},
            "auxiliaries": {},
        }
        for i in range(3)
    ]


def test_nonlinear_differential_equation_on_irregular_times():
    d = response.prepare(example(), "u", "y")
    for r, k in [(1, 0.25), (128, 1 / 64), (0.25, 4)]:
        z = response.memory(d.t, d.x, r).reshape(len(d.x), -1)
        for t, x, g in zip(d.t, d.x, z / (k + z), strict=True):
            w = 0.0
            for a, b, y in zip(t[:-1], t[1:], g, strict=True):

                def rhs(s, v, r=r, k=k, t=t, x=x):
                    return r * (1 - v) * ((1 - v) * np.interp(s, t, x) / k - v)

                w = solve_ivp(rhs, (a, b), [w], rtol=1e-10, atol=1e-12).y[0, -1]
                assert w == pytest.approx(y, abs=1e-8)


def test_profiles_and_interior_including_very_narrow_cells():
    d = response.prepare(example(), "u", "y")
    s = response.Surface(d)
    rng = np.random.default_rng(356)
    for scale in [1, 0.3, 0.04, 0.001, 1e-7, 0]:
        for _ in range(30):
            p0, q0 = rng.uniform([-2, -6], [7 - scale, 2 - scale])
            p1, q1 = p0 + scale, q0 + scale
            val = s.lower((p0, p1, q0, q1))
            for a, b in rng.uniform(size=(3, 2)):
                p, q = p0 + a * scale, q0 + b * scale
                z = s.z(p)
                g = z / (z + 2**q)
                gain = (d.b @ g) / (g @ g)
                assert val <= np.mean((d.b - gain * g) ** 2) + 1e-13
            if scale == 0:
                assert val == pytest.approx(s.values[p0, q0][0], abs=1e-8)


def test_input_contract_and_uninformative_series():
    rows = example()
    d = response.prepare(rows, "u", "y")
    with pytest.raises(ValueError):
        response.Surface(d).lower((-3, 2, -4, 1))
    with pytest.raises(ValueError):
        response.projected_bound(1, 1, 1, math.nan, 1)
    assert response.projected_bound(1, 1, 0, 0, 0) == 0
    rows[0]["trajectory_id"] = "val_0"
    with pytest.raises(ValueError, match="train"):
        response.prepare(rows, "u", "y")
    for r in rows:
        r["inputs"]["u"] = [1] * 5
    with pytest.raises(ValueError):
        response.prepare(rows[1:], "u", "y")


def test_large_panel_has_same_reduction_order_for_one_or_many_profiles():
    rng = np.random.default_rng(345)
    z, b = rng.random(9600), rng.normal(size=9600)
    k = np.linspace(0.05, 40, 16)
    a, y = response.profile(z, b, k)
    for j in range(16):
        v, w = response.profile(z, b, k[j : j + 1])
        assert (v[0], w[0]) == (a[j], y[j])
