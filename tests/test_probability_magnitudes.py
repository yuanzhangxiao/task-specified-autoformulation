"""Reference calculations for the assessment-only effect-size interval."""

import math

import numpy as np
import pytest
from scipy.stats import ncx2

from scripts.probabilistic_assessment import magnitudes as mag


@pytest.mark.parametrize("n,t", [(1, 10), (8, 120), (3, 4.5), (78, 4000)])
def test_inversion(n, t):
    sd = 2.1
    lo, hi = mag.interval(n, t, sd, 0.05)
    assert 0 <= lo < hi
    assert ncx2.cdf(t, n, n * (hi / sd) ** 2 / 2) == pytest.approx(0.025)
    if lo:
        assert ncx2.cdf(t, n, n * (lo / sd) ** 2 / 2) == pytest.approx(0.975)
    else:
        assert ncx2.cdf(t, n, 0) <= 0.975


def test_interval_edges_and_meaning():
    assert mag.interval(4, 0.0, 1.0, 0.05) == (0, 0)
    assert mag.interval(4, 2e8, 1.0, 0.05) == (0, None)
    assert mag.rms(2, (3**2 + 4**2) / 2, 1) == pytest.approx(5 / math.sqrt(2))
    assert mag.summarize(np.ones(50) * 4, 0.5, 0.3, 0.05).evidence == "above"
    assert mag.summarize(np.ones(50), 0.5, 2, 0.05).evidence == "at_or_below"
    assert mag.summarize(np.ones(50), 0.5, 0.2, 0.05).evidence == "unresolved"
    assert mag.power_at(4, 1e-6, 1.0, 0.05) == pytest.approx(0.025)
    assert mag.power_at(4, 200.0, 1.0, 0.05) == 1


def test_fail_closed():
    for n, t, sd, alpha in [
        (0, 4, 1, 0.05),
        (8, -1, 1, 0.05),
        (8, np.inf, 1, 0.05),
        (1, 4, 0, 0.05),
        (1, 4, 1, 1.05),
    ]:
        with pytest.raises(ValueError):
            mag.interval(n, t, sd, alpha)
    with pytest.raises(ArithmeticError):
        mag.tails(4, np.array([0.2]), np.array([1e11]), 3)


@pytest.mark.parametrize("k", [1, 6])
def test_conjugate_tail_vs_independent_simulation(k):
    rng = np.random.default_rng(46)
    s = np.array([0.2, 0.8])
    stats = np.array([16, 36])
    analytical = mag.tails(k, s, stats, 2.0)
    samples = rng.normal(size=(50000, 2, k)) * np.sqrt(s)[None, :, None]
    samples[:, :, 0] += s * np.sqrt(stats)
    actual = (np.sum(samples**2, axis=2) > 2).mean(axis=0)
    assert actual == pytest.approx(analytical, abs=0.008)
