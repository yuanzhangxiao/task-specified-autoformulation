"""Likelihood checks against independent density calculations."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm

from scripts.specification_contrast import contrast, log_bf, whiten


def test_irregular_time_whitening():
    time = np.array([0.1, 0.2, 1.7, 2.0])
    cov = 9 * np.exp(-abs(time[:, None] - time) / 0.8)
    w = whiten(time, np.eye(4), 3, 0.8)
    np.testing.assert_allclose(w @ cov @ w.T, np.eye(4), atol=1e-13)
    assert np.array_equal(whiten(time, np.eye(4), 2, 0), np.eye(4) / 2)


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("score", [-8.0, 0.0, 2.3])
def test_against_normal_integration(positive, score):
    sd = 0.7
    area = norm.cdf(1 / sd) if positive else 1.0
    exact, _ = quad(
        lambda x: norm.pdf(x, 1, sd) * np.exp(x * score - 2 * x**2),
        0 if positive else -np.inf,
        np.inf,
    )
    assert log_bf(score, 4, sd=sd, positive=positive) == pytest.approx(
        np.log(exact / area), abs=1e-10
    )


def test_joint_nuisance_elimination_and_prediction():
    # Each event alone has only a constant response. A shared intercept cannot
    # explain two different levels. Projection must be joint across events.
    x = np.array([1, 1, 3, 3.0])
    z = np.array([4.3, 3.7, 6.1, 6.3])
    both = np.tile([1, -3, 0], (4, 1))
    result = contrast(z, x, both)
    assert result.rank == 1
    assert result.information == pytest.approx(4)
    assert result.score == pytest.approx(4.4)
    q = np.linalg.qr(np.ones((4, 1)), mode="complete")[0][:, 1:]
    expected = multivariate_normal.logpdf(q.T @ z, mean=q.T @ x)
    expected -= multivariate_normal.logpdf(q.T @ z, mean=np.zeros(3))
    assert log_bf(result.score, result.information) == pytest.approx(expected)
    # Even a substantial observed effect is uninformative if it can be
    # reproduced exactly by a common competing response.
    same = contrast(z, x, np.column_stack([both, x]))
    assert same.status == "indistinguishable_at_precision"
    assert same.unadjusted > 0
    assert log_bf(same.score, same.information, sd=2, positive=True) == 0
    assert contrast(z, x * 0, both).status == "identical"


def test_null_bound_and_unsupported_inputs():
    assert log_bf(-1e6, 1, sd=1, positive=True) < -10
    assert contrast(np.ones(2), np.ones(2), np.empty((2, 0))).rank == 0
    for score, info in [(0, -1), (1, 0), (np.nan, 2)]:
        with pytest.raises(ValueError):
            log_bf(score, info)
    with pytest.raises(ValueError):
        contrast([1], [1, 2], [[1]])
    for t, s, ell in [([1, 1], 1, 1), ([1, 2], 0, 0), ([1, 2], 1, -1)]:
        with pytest.raises(ValueError):
            whiten(t, np.eye(2), s, ell)
