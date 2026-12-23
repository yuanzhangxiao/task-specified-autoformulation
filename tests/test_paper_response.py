"""Synthetic checks for the post-evaluation diagnostic. No study data imports."""

import math

import numpy as np
import pytest
from scipy.optimize import linprog

from scripts.paper_evidence import response


def test_constant_and_varying_drive():
    t = np.array([0, 1e-6, 2, 2.4, 3.2])
    v = np.array([-2, 4, -2.7, 0.1])
    for rate in (0, 1e-9, 2.1):
        rho, mass = response.retention(rate, np.diff(t))
        y = [0.4]
        for r, w, x in zip(rho, mass, v, strict=True):
            y.append(r * y[-1] + w * x)
        np.testing.assert_allclose(response.drive(t, y, rate), v, atol=2e-10)
    assert response.drive([4, 5, 7], [5, 6, 6], 0).tolist() == [1, 0]


def test_envelope_is_attainable_against_independent_lp():
    """Minimize the maximum error by LP, with the start fixed exactly."""
    rng = np.random.default_rng(15)
    n = 8
    for rate in (0, 0.411):
        for gain in (-0.9, 0, 1.2):
            h = response.Readout(rate, -0.2, gain, 0, (1,))
            for _ in range(3):
                time = rng.uniform(0.1, 1, n).cumsum()
                y = rng.normal(size=n)
                d = np.diff(time)
                a = np.exp(-rate * d)
                b = (1 - a) / rate if rate else d
                eye = np.eye(n)
                vel = (eye[1:] - a[:, None] * eye[:-1]) / b[:, None]
                rows = np.vstack([vel, -vel, eye, -eye])
                err = np.repeat([0, -1], [2 * (n - 1), 2 * n])
                bounds = [(y[0], y[0]), *[(None, None)] * (n - 1), (0, None)]
                c = np.ones(n - 1) * h.center
                res = linprog(
                    [0] * n + [1],
                    np.c_[rows, err],
                    np.r_[c + abs(gain), abs(gain) - c, y, -y],
                    bounds=bounds,
                )
                assert res.success
                result = response.envelope(time, y, h)
                assert result["minimum_max_error"] == pytest.approx(res.fun, abs=2e-9)
    flat = response.Readout(0, 0, 1, 0, (1,))
    assert response.envelope([1, 2], [3, 4], flat)["witness"] is None
    assert response.envelope([1, 2], [3, 0], flat)["minimum_max_error"] == 2.0


def test_rk4_and_source_derivative():
    law = response.Readout(3, -1, -2, 0.01, (3, -4))
    assert law.lipschitz == 10
    starts = np.array([[1, 2], [0.02, -0.1], [0.1, 0.2], [3, -2]])
    g = law.drive(starts)
    for z in [0, 0.244, 1]:
        y, h = -2.5, 0.2
        r = z / h
        k1 = -r * y + g[0]
        k2 = -r * (y + h * k1 / 2) + g[1]
        k3 = -r * (y + h * k2 / 2) + g[2]
        k4 = -r * (y + h * k3) + g[3]
        expected = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        a, w = response.rk4_weights(r, h)
        assert 0 < a <= 1 and w.min() > 0 and w.sum() <= h + 1e-14
        assert a * y + w @ g == pytest.approx(expected)


@pytest.mark.parametrize("v", [[2, 1, 4], [0, 4, 2], [0, 2, 6], [0, 4, 6], [2, 2, 2]])
def test_decay_independent_bound(v):
    result = response.cycle_bound(v, 1.5, 0.5, 0.21)
    x, y = np.diff(v)
    a = np.linspace(0, 1, 10001)
    diff = abs(y - a * x)
    d = np.maximum(diff - 1.5 * 0.5 * 0.21, 0) / (2 + 2 * a)
    assert d.min() == pytest.approx(result["minimum_max_error_bound"])
    assert diff.min() == pytest.approx(result["min_required_offset_change"])
    assert result["min_exact_slope"] == pytest.approx(diff.min() / 0.75)
    if x * y < 0:
        assert response.cycle_bound(v, 1, 0, 4)["irreconcilable_equal_states"]


def test_reject_invalid_inputs():
    for t, y in [([1, 1], [2, 3]), ([1, 2, 3], [2, 3]), ([0, 1], [2, math.inf])]:
        with pytest.raises(ValueError):
            response.drive(t, y, 1)
    for value in (-1, math.nan, math.inf):
        with pytest.raises(ValueError):
            response.Readout(value, 1, 1, 1, (2,))
        with pytest.raises(ValueError):
            response.retention(value, 1)
        with pytest.raises(ValueError):
            response.cycle_bound([0, 1, 0], 1, 0.1, value)
    with pytest.raises(ValueError):
        response.rk4_weights(2, 0.501)
