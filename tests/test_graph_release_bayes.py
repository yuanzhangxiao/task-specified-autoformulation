"""Small, independently calculable likelihood and budget controls."""

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import multivariate_normal

from scripts.graph_release import bayes, budget
from scripts.graph_release.topology import Fact


def _branch(x, mu=None):
    if mu is None:
        mu = np.zeros(len(x))
    return bayes.Branch("a", frozenset(), mu, np.asarray(x, float))


def test_normal_integral_equals_dense_density_and_two_stage_factorization():
    rng = np.random.default_rng(300)
    for size in (0, 2, 9):
        x = rng.normal(size=(7, size))
        data = rng.normal(size=7)
        mean = rng.normal(size=7)
        prior = _branch(x, mean)
        score, upper = prior.scores(data)
        dense = (
            multivariate_normal.logpdf(data, mean, cov=np.eye(7) + x @ x.T)
            + 7 * np.log(2 * np.pi) / 2
        )
        assert score == pytest.approx(dense, abs=1e-12)
        posterior, a = _branch(x[:3], mean[:3]).posterior_predictive(
            data[:3], _branch(x[3:], mean[3:])
        )
        assert a + posterior.scores(data[3:])[0] == pytest.approx(dense, abs=1e-12)
        assert score <= upper + 1e-12
        assert upper <= 1e-14
        with pytest.raises(ValueError):
            prior.scores([1])


def test_joint_truth_is_not_product_and_bayes_factor_conditions_on_text_once():
    u, v = Fact("u", "y"), Fact("v", "y")
    claim = bayes.Claim((frozenset([u]), frozenset([v])))
    truth = np.array([claim.holds(frozenset([u, v])), claim.holds(frozenset())])
    lp = bayes.statement_update(np.zeros(2), truth, True, 0.8)
    prior = np.exp(lp)
    assert prior == pytest.approx([0.8, 0.2])
    m = np.log([0.1, 0.4])
    result = bayes.assess(lp, m, m)
    report = result.statement(truth)
    assert report["posterior"] == pytest.approx(0.5)
    assert report["log_bayes_factor"] == pytest.approx(np.log(0.25))
    assert result.statement(np.ones(2, bool))["log_bayes_factor"] is None


def test_mixture_exclusions_have_simultaneous_posterior_mass_bound():
    rng = np.random.default_rng(43)
    for _ in range(10):
        m = -rng.exponential(scale=8, size=(400, 30))
        lp = rng.normal(size=(400, 30))
        review = bayes.assess(lp, m, m + 0.1)
        prior_mass = np.sum(review.removed * np.exp(review.log_prior), axis=1)
        assert np.all(review.mass_removed() <= 0.05 * prior_mass + 1e-14)
    assert bayes.family_power(3, 0, 1, 0.05) == pytest.approx(
        ndtr(1.5 - np.log(20) / 3)
    )
    with pytest.raises(ValueError):
        bayes.assess(lp, m, m - 0.1)
    with pytest.raises(ValueError):
        bayes.assess(lp, m, m, reserve=0.1)
    warning = bayes.assess(
        np.zeros(2),
        np.full(2, -99.0),
        np.full(2, -99.0),
        outside=np.array(-2.0),
        reserve=0.1,
    )
    assert warning.removed.all()


def test_posterior_envelope_holds_even_at_early_exit_and_on_joint_claims():
    rng = np.random.default_rng(7)
    for _ in range(30):
        m = -rng.exponential(scale=10, size=25)
        u = m + rng.random(25)
        w = rng.normal(size=25)
        c = tuple(rng.random(25) < 0.6 for j in range(4))
        full = bayes.assess(w, m, u)
        for cap in (None, 3):
            result = budget.bounded_search(
                w, u, lambda i, x=m: float(x[i]), c, tolerance=0.06, calls=cap
            )
            actual = np.exp(full.log_mass)[
                list(set(range(25)) - set(result.evaluated))
            ].sum()
            assert actual <= result.tv_bound + 1e-12
            assert set(result.excluded) <= set(np.flatnonzero(full.removed))
            assert cap or result.tv_bound <= 0.06 + 1e-12
            for h, (lo, hi) in zip(c, result.intervals, strict=True):
                assert lo - 1e-12 <= full.statement(h)["posterior"] <= hi + 1e-12
    assert budget.partition_upper([1, 2, 3, 9], [0, 0, 0, 1]) == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="violates"):
        budget.bounded_search([0.0], [-1.0], lambda i: 0.0, (), tolerance=0.5)
