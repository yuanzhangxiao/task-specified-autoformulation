"""Compare the analytic two-point formula to independent linear programming."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linprog

from scripts.bounded_readout import bounds as b


def solve(t, y, d, center, amp):
    n = len(y)
    a, g = b.transition(np.diff(t), d)
    diff = np.eye(n)[1:] - a[:, None] * np.eye(n)[:-1]
    box = np.vstack([np.eye(n), -np.eye(n)])
    rows = np.block(
        [
            [diff, np.zeros((n - 1, 1))],
            [-diff, np.zeros((n - 1, 1))],
            [box, -np.ones((2 * n, 1))],
        ]
    )
    rhs = np.r_[(center + amp) * g, (-center + amp) * g, y, -y]
    result = linprog(
        np.r_[np.zeros(n), 1],
        A_ub=rows,
        b_ub=rhs,
        bounds=[(y[0], y[0])] + [(None, None)] * (n - 1) + [(0, None)],
    )
    assert result.success
    return result.fun


@pytest.mark.parametrize("decay", [0.0, 1.0e-9, 0.5, 7.0])
def test_exact_relaxed_bound_and_constructive_optimum(decay):
    rng = np.random.default_rng(11)
    for n in (2, 4, 7, 12, 29):
        t = rng.uniform(0.01, 1.5, n).cumsum()
        y = rng.normal(size=n)
        args = (t, y, decay, -0.6, 0.9)
        radius = b.bound(*args).radius
        assert radius == pytest.approx(solve(*args), abs=1.0e-7)
        x, u = b.recover(*args, radius)
        assert x[0] == y[0]
        assert max(abs(x - y)) == pytest.approx(radius, abs=1.0e-11)
        assert (abs(u + 0.6) <= 0.9 + 1.0e-10).all()
        if radius > 1.0e-7:
            assert b.recover(*args, radius - 1.0e-7) is None
        delta = b.exposure(*args, radius=0.1)
        assert b.bound(t, y, decay, -0.6, 0.9 + delta).radius <= 0.1 + 1.0e-12
        if delta > 1.0e-7:
            assert b.bound(t, y, decay, -0.6, 0.9 + delta - 1.0e-7).radius > 0.1


def test_nonadjacent_extrema_and_initial_exactness():
    t, y = [0, 1, 2, 3], [1, 1, 0, -1]
    w = b.bound(t, y, 0.0, 0.0, 0.25)
    assert w.left == 0 and w.right == 3 and w.radius == 1.25
    report = b.describe([SimpleNamespace(t=t, y=np.array(y))], 0.0, 0.0, 0.25)
    assert report["outside_fraction"] == 2 / 3
    assert report["max_error_bound"] == 1.25
    assert b.exposure(t, y, 0.0, 0.0, 0.25) == 0.75


def test_invalid_data_and_source():
    for times in ([0, 0], [1, 0], [0, np.nan]):
        with pytest.raises(ValueError):
            b.bound(times, [1, 2], 0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        b.recover([0, 1], [1, 1], 1.0, 0.0, 1.0, -0.01)
    with pytest.raises(ValueError):
        b.rates([0, 1], [0, 1], -1.0)
