"""AR forecast envelope, proper conditioning and unknown measurement variance."""

import numpy as np
import pytest
from scipy.linalg import block_diag, toeplitz
from scipy.stats import multivariate_normal

from scripts.graph_release import bayes, innovations


def test_joint_and_conditional_predictive_match_correlated_normal():
    rng = np.random.default_rng(4567)
    y = rng.normal(size=9)
    lengths = (5, 4)
    b = bayes.Branch("y", frozenset(), rng.normal(size=9), rng.normal(size=(9, 2)))
    noise = ((0.45, 0.5),)
    a, s = noise[0]
    cov = (
        s * s * block_diag(*(toeplitz(a ** np.arange(t)) for t in lengths))
        + b.loadings @ b.loadings.T
    )
    joint, initial = innovations.predictive(y, b, lengths, noise)
    assert joint == pytest.approx(
        multivariate_normal.logpdf(y, b.mu, cov) + 4.5 * np.log(2 * np.pi)
    )
    ix = [0, 5]
    assert initial == pytest.approx(
        multivariate_normal.logpdf(y[ix], b.mu[ix], cov[np.ix_(ix, ix)])
        + np.log(2 * np.pi)
    )
    z = innovations.assess(y, (b,), lengths, [0.0], noise=noise)
    assert z.log_predictive == pytest.approx(joint - initial)
    assert not z.rejected.any()
    with pytest.raises(ValueError, match="grid"):
        innovations.predictive(y, b, lengths, ((1.0, 3.0),))


def test_continuous_upper_dominates_even_off_grid_and_near_singular():
    rng = np.random.default_rng(576)
    x = rng.normal(size=(40, 3))
    y = rng.normal(size=(64, len(x)))
    lengths = (10, 14, 16)
    b = bayes.Branch("b", frozenset(), np.zeros(len(x)), x)
    cap = innovations.upper(y, b, lengths)
    assert np.isfinite(cap).all()
    mask = np.delete(np.arange(len(x)), [0, 10, 24])
    for rho in np.linspace(-1.0, 1.0, 37):
        data = y[:, mask] - rho * y[:, mask - 1]
        design = x[mask] - rho * x[mask - 1]
        model = design @ np.linalg.lstsq(design, data.T, rcond=None)[0]
        best = -0.5 * len(mask) * (1.0 + np.log(np.mean((data - model.T) ** 2, axis=1)))
        assert np.all(best <= cap + 1e-10)
    assert np.isposinf(innovations.upper(x[:, 0], b, lengths))
    with pytest.raises(ValueError):
        innovations.upper(y, b, (40, 1))


def test_degenerate_predictor_can_still_warn_about_omitted_family():
    y = np.tile([0.0, 4.0, -8.0, 11.0, -4.0, 23.0, -20.0, -36.0], 6)
    b = bayes.Branch("zero", frozenset(), np.zeros_like(y), np.empty((len(y), 0)))
    extra = bayes.Branch("shape", frozenset(), y, np.empty((len(y), 0)))
    r = innovations.assess(y, (b,), (8,) * 6, [0.0], outside=extra, reserve=0.01)
    assert r.rejected.all() and r.outside_posterior > 0.99
