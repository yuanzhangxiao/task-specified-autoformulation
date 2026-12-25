"""Regressions for exact aliases, redundant directions and cancellation."""

import numpy as np
import pytest

from scripts.graph_release.bayes import Branch
from scripts.pathway_assessment.geometry import basis, equal_covariance
from scripts.pathway_assessment.inference import compare
from scripts.pathway_assessment.questions import summarize


def _run(x, y, data):
    bank = tuple(
        Branch(str(i), frozenset(), np.zeros(len(a)), a) for i, a in enumerate([x, y])
    )
    e = compare(bank, data, probabilities=[1, 1], alpha=0.025)
    return e, summarize(e, {"route": (True, False)}).entire


def test_gaussian_law_is_invariant_to_coordinates():
    a = np.array([[3.0, 4.0], [0.0, 0.0]])
    b = np.array([[-5.0], [0.0]])
    assert equal_covariance(a, b)
    e, r = _run(a, b, [[1, 0], [0, 100]])
    assert e.aliases == ((0, 1),)
    assert (e.common_df, e.branch_df) == (1, (0, 0))
    assert r.readout(0)["range"] == [0, 1]
    assert r.readout(1)["decision"] == "no_family_survives"
    assert not equal_covariance(a, np.nextafter(b, 1))


def test_covariance_checks_cross_products_beyond_marginals():
    a = np.array([[1.0, 1.0], [2.0, 1.0], [0.0, 3.0], [1.0, 0.0]])
    b = a[:, ::-1].copy()
    assert equal_covariance(a, b)
    b[1] *= -1
    assert not equal_covariance(a, b)
    assert not equal_covariance(np.zeros_like(b), np.full_like(b, 1e-200))


def test_near_cancellation_does_not_remove_real_direction():
    eps = np.finfo(float).eps
    e1 = np.eye(8)[:, 0]
    x = np.column_stack([np.ones(8), np.ones(8) + eps * e1])
    mean = x @ np.array([-32 / eps, 32 / eps])
    np.testing.assert_array_equal(mean, 32 * e1)
    data = mean + np.random.default_rng(351).normal(size=(4096, 8))
    e, answer = _run(x, e1[:, None], np.vstack([mean, data]))
    assert e.branch_df == (0, 1)
    assert e.survives[0, 0] and e.survives[:, 0].mean() > 0.975
    assert "challenge" not in answer.status
    q = basis(x)
    np.testing.assert_allclose(q @ (q.T @ mean), mean, atol=1e-12)


def test_scale_and_rounding():
    a = np.eye(3)
    np.testing.assert_allclose(basis(a * 1e-250).T @ basis(a * 1e-250), a)
    q = basis(np.c_[a[:, 0], a[:, 1], a[:, 0] + a[:, 1]])
    assert q.shape == (3, 2)
    _, r = _run(a, -a, np.random.default_rng(4).normal(size=(200, 3)))
    for i in range(200):
        x = r.readout(i)
        lo, hi = x["range"]
        assert 0 <= lo <= x["probability"] <= hi <= 1
    with pytest.raises(ArithmeticError):
        basis(np.array([[1, np.inf]]))
