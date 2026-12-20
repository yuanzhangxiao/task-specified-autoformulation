"""The exposure response integrates impulses and agrees on finer grids."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.shape_response import waves


@pytest.mark.parametrize(
    "rate,power,accel", [(2.0, 1.0, 0.0), (4.4, 3.5, 0.6), (320.0, 2.0, 0.4)]
)
def test_pools_agree_with_independent_ode_and_check_time_alignment(rate, power, accel):
    t = np.linspace(0.0, 1.0, 641)
    v = np.interp(
        t, [0.0, 0.1, 0.2, 0.25, 0.55, 0.8, 1.0], [0.0, 1.0, 0.0, 0.7, 0.4, 0.0, 1.0]
    )

    def rhs(s, x):
        u = np.interp(s, t, v)
        r = rate * (1.0 + accel * x[0])
        return [u, u - r * x[1], r * (x[1] - x[2])]

    y = solve_ivp(
        rhs,
        (0.0, 1.0),
        [0.0, 0.0, 0.0],
        t_eval=t,
        rtol=1e-10,
        atol=1e-12,
        max_step=0.001,
    ).y
    design = waves.Exposure(t, np.stack([v, 0 * v, v]))
    r = design.wave(rate, power, accel)
    a = np.e * y[2]
    ref = a * ((a + waves.EPS) / (y[0] + waves.EPS)) ** (power - 1.0)
    assert r[0] == pytest.approx(ref, abs=2e-8)
    assert r[1] == pytest.approx(0.0)
    assert r[2] == pytest.approx(r[0])
    assert np.all(r[0] <= design.m[0] + 1e-10)
    assert np.array_equal(
        r[0, :177],
        waves.Exposure(t[:177], v[:177][None, :]).wave(rate, power, accel)[0],
    )
    with pytest.raises(ValueError):
        design.wave(-1.0, 1.0)


def test_resolution_and_dose():
    t = np.array([0.0, 1.0, 3.0])
    u = np.array([[0.0, 4.0, 0.0]])
    fine, v = waves.refine(t, u, 2)
    assert np.allclose(fine, [0.0, 0.5, 1.0, 2.0, 3.0])
    assert np.allclose(v, [[0.0, 2.0, 4.0, 2.0, 0.0]])
    wave = waves.Exposure(fine, v)
    assert wave.m[0, -1] == pytest.approx(6.0)
    with pytest.raises(ValueError):
        waves.Exposure(t, -u)
