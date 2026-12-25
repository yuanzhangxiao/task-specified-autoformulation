"""A generic function-class certificate compared with independent optimization."""

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from scipy.stats import norm

from scripts.pathway_assessment.regularity import bounds, gaussian_radii, standardized


def _program(x, y, s, r):
    n = len(y)
    d = cdist(x, x, "chebyshev")
    a, b = [], []
    for i in range(n):
        e = np.eye(n)[i]
        a.extend([np.r_[e, -1], np.r_[-e, -1]])
        b.extend([y[i] + r[i], -y[i] + r[i]])
        for j in range(n):
            a.append(np.r_[e - np.eye(n)[j], 0])
            b.append(s * d[i, j])
    result = linprog(
        np.r_[np.zeros(n), 1], a, b, bounds=[(None, None)] * n + [(0, None)]
    )
    assert result.success
    return result.fun


def test_bounds_attainable_and_exact_even_when_some_features_are_identical():
    rng = np.random.default_rng(408)
    x, y = rng.normal(size=(9, 3)), rng.normal(size=9)
    x[0] = x[1]
    r = rng.uniform(0, 0.2, size=9)
    grid = (0.0, 0.1, 1.0, 100.0)
    out = bounds(x, y, slopes=grid, radii=r, block=3)
    for s, a in zip(grid, out, strict=True):
        assert a.error == pytest.approx(_program(x, y, s, r), abs=1e-9)
        f = np.min(y + r + a.error + s * cdist(x, x, "chebyshev"), axis=1)
        assert np.all(abs(y - f) <= r + a.error + 1e-10)
        assert a.error == pytest.approx(max(0, (a.observed_gap - a.allowed_gap) / 2))
    assert out[-1].error == pytest.approx(max(0, (abs(y[0] - y[1]) - r[0] - r[1]) / 2))


def test_same_argument_noise_and_unit_change():
    s = np.ones(5)
    r = gaussian_radii(s, alpha=0.025)
    assert 2 * norm.sf(r[0]) * 5 == pytest.approx(0.025)
    assert bounds(np.ones((5, 1)), s, slopes=(0.0,), radii=r)[0].error == 0
    x = np.arange(5.0).reshape(-1, 1)
    a, b = [standardized(u * x, u * x[:, 0] ** 2, (0.3,))[0] for u in (1, 100)]
    assert a["error"] == pytest.approx(b["error"])
    assert a["physical_error"] * 100 == pytest.approx(b["physical_error"])


def test_invalid_input():
    with pytest.raises(ValueError):
        gaussian_radii(np.array([0, 1]), alpha=0.05)
    with pytest.raises(ValueError):
        bounds(np.ones((5, 1)), np.ones(4), slopes=(1.0,))
    with pytest.raises(ValueError):
        standardized(np.ones((2, 1)), np.arange(2.0), (1.0,))


def test_inverse_bound_and_infeasible_tie():
    from scripts.pathway_assessment.regularity import minimum_slopes

    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    y = np.array([1.0, 4.0, 3.0, 5.0])
    result = minimum_slopes(x, y, (0.0, 0.1), block=1)
    assert result[0]["minimum"] == pytest.approx(3 * x[:, 0].std() / y.std())
    assert standardized(x, y, (result[1]["minimum"],))[0]["error"] == pytest.approx(0.1)
    x[0] = x[1]
    assert minimum_slopes(x, y, (0.0,))[0]["minimum"] is None
