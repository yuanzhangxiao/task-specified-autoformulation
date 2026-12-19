"""Continuum profiles against independent continuous optimization."""

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from scripts.graph_release import bayes, envelope


def test_interval_controls_true_profile_and_contracts_quadratically():
    rng = np.random.default_rng(407)
    m = rng.normal(size=(52, 4))
    z = rng.normal(size=52)
    d = rng.normal(size=52)
    b = bayes.Branch("model", frozenset(), z, m)
    ix = np.delete(np.arange(52), [0, 20])

    def score(r):
        x = m[ix] - r * m[ix - 1]
        a = d[ix] - r * d[ix - 1]
        return np.linalg.norm(a - x @ np.linalg.lstsq(x, a, rcond=None)[0]) ** 2

    best = minimize_scalar(
        score, bounds=(-1.0, 1.0), method="bounded", options={"xatol": 1e-13}
    ).fun
    best = min(best, score(-1.0), score(1.0))
    gaps = []
    for size in [16, 32, 64, 128]:
        a = envelope.profile(d + z, b, (20, 32), cells=size)
        assert a.lower <= best + 1e-10 and best <= a.possible + 1e-9
        gaps.append(a.possible - a.lower)
    assert gaps[-1] < gaps[0] / 25
    with pytest.raises(ValueError):
        envelope.profile(d, b, (20, 32), cells=0)


def test_dependent_and_empty_regressions_and_unknown_claim():
    n = 20
    t = np.arange(n, dtype=float)
    for x in [np.empty((n, 0)), np.column_stack((t, t)), np.column_stack((t, -t))]:
        b = bayes.Branch("b", frozenset(), np.zeros(n), x)
        a = envelope.profile(np.stack([t, 2 * t]), b, (20,))
        assert np.all(a.lower <= a.possible + 1e-10)
        if x.shape[1]:
            assert np.all(np.isposinf(a.log_upper))
    assert envelope.open_interval(0.8, 0.25) == pytest.approx((0.6, 0.85))
    with pytest.raises(ValueError):
        envelope.open_interval(1.2, 0.5)
