"""Numerical and decision checks against the independent Gaussian oracle."""

import numpy as np
import pytest
from scipy.special import softmax
from scipy.stats import chi2

from scripts.competing_hypotheses import prospective
from scripts.competing_hypotheses.proximity import Design, Point
from scripts.efficient_assessment.refinement import Menu, assess, interval


def experiment(r: int, k: int, seed: int):
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(k, r))
    means[-1] = means[0]
    d = Design(
        ("X",),
        tuple(
            Point(str(i), frozenset({"X"} if i else set()), m, True, {})
            for i, m in enumerate(means)
        ),
    )
    return rng, d, prospective.compress(d)


@pytest.mark.parametrize("r,k", [(3, 3), (31, 20), (9, 45), (30, 2), (8, 12)])
@pytest.mark.parametrize("noise", [0.05, 0.7, 3.0])
def test_all_claims_including_conflicting_aliases(r, k, noise):
    rng, d, g = experiment(r, k, 32)
    n = 90
    prior = rng.dirichlet(np.ones(k))
    y = g.directions[rng.integers(0, k, size=n)] / noise + rng.normal(
        size=(n, g.directions.shape[1])
    )
    z = rng.chisquare(g.shared, size=n) if g.shared else np.zeros(n)
    exact = prospective.evidence(d, g, prior, noise, y, z)
    menu = Menu.prepare(g, prior, noise)
    for eps, random in ((0.01, None), (0.01, rng), (0.45, None), (0.0, None)):
        outcome = assess(menu, y, z, alpha=0.025, epsilon=eps, random=random)
        tv = (
            np.sum(abs(outcome.probabilities - softmax(exact.log_mass, axis=1)), axis=1)
            / 2
        )
        assert np.all(tv <= outcome.error + 1e-12)
        np.testing.assert_array_equal(outcome.survives, exact.survives)
        assert np.all(outcome.error <= eps)
        assert np.all(outcome.full <= k - 1)
        np.testing.assert_allclose(
            outcome.probabilities[:, 0] * prior[-1],
            outcome.probabilities[:, -1] * prior[0],
            atol=1e-15,
        )


def test_zero_rank_and_no_remaining_survivor_keep_prior():
    q = prospective.Projection(np.zeros((2, 0)), 5, ((0, 1),))
    menu = Menu.prepare(q, np.array([0.7, 0.3]), 1.0)
    a = assess(
        menu, np.zeros((2, 0)), np.array([0.0, 1000.0]), alpha=0.025, epsilon=0.01
    )
    assert not np.any(a.full) and a.survives[0].all() and not a.survives[1].any()
    np.testing.assert_allclose(a.probabilities, [[0.7, 0.3], [0.7, 0.3]])


def test_exact_boundary_refined_for_tiny_prior_and_distant_laws_skipped():
    k = 24
    x = 100 * np.eye(k)
    x[0] *= 0.0
    x[1, 1] = np.sqrt(chi2.isf(0.0125, k))
    g = prospective.Projection(x, 0, tuple((i,) for i in range(k)))
    prior = np.ones(k)
    prior[1] = 1.0e-30
    m = Menu.prepare(g, prior / prior.sum(), 1.0)
    y = np.zeros((1, k))
    low, high = interval(m, y)
    sq = np.sum(x * x, axis=1)
    assert np.all((low <= sq) & (sq <= high))
    a = assess(m, y, np.zeros(1), alpha=0.025, epsilon=0.01)
    assert 1 <= a.mandatory[0] <= a.full[0] < k
    np.testing.assert_array_equal(a.survives[0], chi2.sf(sq, k) >= 0.0125)


def test_bad_group_bad_observation_and_invalid_tolerance():
    rng, _d, g = experiment(20, 15, 90)
    prior = np.ones(15) / 15
    wrong = prospective.Projection(
        g.directions, 1, ((0, 1), *tuple((i,) for i in range(2, 15)))
    )
    with pytest.raises(ValueError, match="differ"):
        Menu.prepare(wrong, prior, 1.0)
    m = Menu.prepare(g, prior, 1.0)
    y = rng.normal(size=(1, m.means.shape[1]))
    for z, t in (
        (np.zeros(1), 1.0),
        (np.array([-0.3]), 0.01),
        (np.array([np.nan]), 0.01),
    ):
        with pytest.raises(ValueError):
            assess(m, y, z, alpha=0.025, epsilon=t)
