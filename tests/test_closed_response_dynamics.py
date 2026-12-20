"""Direction, unit scaling, short input corners and the initial condition."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.closed_response import dynamics as d

pytest.importorskip("casadi")


def law():
    g = {
        "targets": ["p", "q"],
        "interact": True,
        "depth": 2,
        "slow": 1,
        "adapt": "feedback",
        "speed": "level",
        "orientation": -1.0,
        "layout": {
            "inputs": ["f", "w"],
            "auxiliaries": ["aux"],
            "covariates": [],
            "initial": ["p", "q"],
        },
        "driver": {
            "driver": "f",
            "duration": 4.0,
            "area": 4.0,
            "zero": 0.0,
            "sign": -1,
        },
        "ports": [[1]],
        "loss": {"name": "aux", "origin": 1.0, "weight": 0.1},
        "external": [{"name": "w", "origin": 10.0, "scale": 2.0}],
        "units": [0.3, 8.0],
        "center": [12.0, 0.0],
        "cap": [10.0, 25.0],
    }
    p = np.array(
        [
            18.0,
            6.0,
            1.0,
            3.0,
            5.0,
            9.0,
            0.4,
            0.1,
            0.02,
            0.04,
            0.2,
            0.3,
            0.6,
            4.0,
            2.0,
            15.0,
            -2.0,
        ]
    )
    t = np.linspace(13.0, 17.0, 101)
    event = {
        "time": t.tolist(),
        "inputs": {
            "w": (10.0 + np.cos(t)).tolist(),
            "f": (-np.maximum(0.0, 1.0 - abs(t - 15.0) * 2.0)).tolist(),
        },
        "auxiliaries": {"aux": (1.0 + np.sin(t)).tolist()},
        "initial": {"p": 12.1, "q": 0.3},
        "covariates": {},
    }
    return g, p, event


def test_equations_and_causal_rollouts():
    g, p, e = law()
    params = {key: float(v) for (key, _, _), v in zip(d.names(g), p, strict=True)}
    assert (d.vector(g, params) == p).all()
    t, x0, w = d.signals(g, e)
    z = np.r_[x0, np.zeros(d.dimensions(g) - 2)]

    def fun(s, x):
        return d.rhs(g, x, np.array([np.interp(s, t, c) for c in w.T]), p)

    ref = solve_ivp(
        fun, [0.0, 1.0], z, t_eval=t, rtol=1.0e-10, atol=1.0e-11, max_step=0.001
    )
    op = d.Solver(g, [e, e], factor=4, tangent=True)
    a, b = op(p)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a[..., 0], ref.y[:2, 1:].T, rtol=1e-5, atol=1e-6)
    v = np.random.default_rng(9).normal(size=p.shape) * p
    diff = (op(p + 1e-6 * v)[0][..., 0] - op(p - 1.0e-6 * v)[0][..., 0]) / 2e-6
    np.testing.assert_allclose(a[..., 1:] @ v, diff, atol=2e-6, rtol=2e-5)
    m = {"graph": g, "coefficients": params}
    out = d.simulate(m, [e])[0]
    assert out["q"][0] == e["initial"]["q"]
    np.testing.assert_allclose(out["p"], 12 + 0.3 * ref.y[0], atol=2.0e-6)
    with pytest.raises(ValueError):
        d.simulate(m, [e | {"targets": {"q": [0, 0]}}])
    with pytest.raises(ValueError):
        d.vector(g, params | {"return_rate": -1.0})
