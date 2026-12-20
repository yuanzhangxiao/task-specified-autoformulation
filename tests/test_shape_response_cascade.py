"""Synthetic transfers exercise the generated equations, not a benchmark."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.shape_response import cascade, coupling

pytest.importorskip("casadi")


def fixture(mode):
    g = {
        "names": ["a", "b", "c"],
        "matrix": [[-1.0, 0.0, -2.0], [0.0, -0.7, 0.0], [0.0, 5.0, -5.0]],
        "cap": [8.0, 20.0],
        "depth": 2,
        "slow": 2,
        "interact": True,
        "adapt": mode,
    }
    p = np.array(
        [20.0, 8.0, 1.0, 2.0, 6.0, 8.0, 0.8, 0.06, 0.08, 0.01]
        + ([0.4, 0.2] if mode else [])
    )
    t = np.linspace(1.0, 3.0, 51)
    u = np.interp(t, [1.0, 1.2, 1.4, 2.0, 2.2, 3.0], [0.0, 5.0, 0.0, 0.0, 3.0, 0.0])
    d = {"driver": "push", "area": 2.0, "sign": 1, "duration": 2.0, "zero": 0.0}

    def stimulus(scale):
        return {"time": t.tolist(), "inputs": {"push": (scale * u).tolist()}}

    return g, d, p, t, u, [stimulus(s) for s in [1.0, 0.0, 0.5, 1.0]]


@pytest.mark.parametrize("mode", [False, True, "routing", "feedback"])
def test_analytic_tangents_match_differences_and_ode_under_reset(mode):
    g, d, p, t, u, e = fixture(mode)
    op = cascade.Integrator(g, d, e, tangent=True)
    y = op(p)
    assert np.allclose(y[0], y[3]) and np.allclose(y[1], 0.0)
    delta = np.diag(np.maximum(1.0, np.abs(p)) * 1.0e-6)
    for j, v in enumerate(delta):
        numeric = (op(p + v)[2][:, :, 0] - op(p - v)[2][:, :, 0]) / (2.0 * v[j])
        np.testing.assert_allclose(y[2][:, :, j + 1], numeric, atol=3.0e-8, rtol=1.0e-6)
    s = (t - 1.0) / 2.0
    ref = solve_ivp(
        lambda a, z: cascade.rhs(g, z, np.interp(a, s, u), p),
        (0.0, 1.0),
        np.zeros(cascade.count(g)),
        t_eval=s[1:],
        max_step=0.002,
        rtol=1.0e-10,
        atol=1.0e-11,
    ).y[:2]
    output = cascade.Integrator(g, d, e, factor=5)(p)[0]
    np.testing.assert_allclose(output[:, :, 0].T, ref, atol=4.0e-6)
    with pytest.raises(ValueError):
        cascade.vector(g, {})
    with pytest.raises(ValueError):
        cascade.Integrator(g, d, e, factor=0)


def test_reconstructed_link_has_no_spurious_route_through_an_unreachable_state():
    m = {
        "A": [
            [-2.0, 0.0, 0.0, 0.4],
            [0.5, -1.0, 0.0, 0.0],
            [0.0, 3.0, -4.0, 0.0],
            [0.0, 0.0, 0.0, -2.0],
        ],
        "states": ["x", "mem", "y", "unused"],
    }
    names, matrix = coupling.section(m, [2, 0], np.array([0.5, 4.0]), 1.0)
    assert names == ["y", "x", "mem"]
    t = np.linspace(0.0, 1.0, 101)
    field = t[None, :, None] * np.array([0.0, 1.0])
    deriv, links = coupling.reconstruct(matrix, field)
    assert np.allclose(deriv[:, :, 1], 1.0)
    assert np.allclose(links[:, :, 0], 12.0 * (t - 1.0 + np.exp(-t)))
    assert np.allclose(links[:, :, 1], -2.0 * t)
