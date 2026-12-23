"""Likelihood and conditional predictor checks against the earlier branch API."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from scripts.graph_release import bayes
from scripts.graph_release.topology import Fact
from scripts.ordered_assessment import bank, geometry


def design():
    a = np.zeros((3, 2, 6))
    a[0, 0, 1] = 3
    a[2, 1, 1] = 4
    return bank.Design(np.array([0, 1, 3, 4, 5, 8]), 0, a, a[::-1] * 2, 0.4, 1)


@pytest.mark.parametrize("name", bank.MENUS)
@pytest.mark.parametrize("rho", [0.0, 0.8])
def test_joint_marginal_preserves_fit_uncertainty(name, rho):
    d = replace(design(), rho=rho)
    m = bank.Bank.prepare(d, name)
    y = np.random.default_rng(32).normal(size=30)
    pos, weights = m.issue(y[:15])
    posterior, family = m.audit(y[:15], y[15:])
    assert 0 <= family <= 1
    yw = geometry.whiten(y, 5, rho)
    fit, joint = [], []
    for i, x in enumerate(bank.equations(d, name)):
        v = geometry.whiten(x, 5, rho)
        sig = np.eye(30) + v @ v.T
        joint.append(multivariate_normal.logpdf(yw, cov=sig))
        fit.append(multivariate_normal.logpdf(yw[:15], cov=sig[:15, :15]))
        q = bayes.Branch("x", frozenset(), np.zeros(15), v[:15])
        nxt = bayes.Branch("x", frozenset(), np.zeros(15), x[15:])
        u, _ = q.posterior_predictive(yw[:15], nxt)
        p = m.models[i].predictor(pos[i])
        assert p.mu == pytest.approx(u.mu, abs=1e-11)
        assert p.loadings @ p.loadings.T == pytest.approx(
            u.loadings @ u.loadings.T, abs=1e-11
        )
        assert (Fact("u", "y") in p.support) == (i > 0)
        assert (Fact("u", "y", "memory") in p.support) == (i == 2)
    assert weights == pytest.approx(bayes.normalize(fit), abs=1e-10)
    assert posterior == pytest.approx(bayes.normalize(joint), abs=1e-10)


def test_held_input_cannot_affect_memory_before_its_interval():
    d = design()
    f = d.a[:, 0, :]
    m = bank.filtered(d.time, f, 2)
    assert m[0, :2].tolist() == [0, 0]
    assert m[0, 2] == pytest.approx(3 * (1 - np.exp(-4)))
    assert m[0, 3] == pytest.approx(m[0, 2] * np.exp(-2))
    assert d.response(f, fitting=True).shape == (15,)
    assert np.array_equal(
        bank.equations(d, "small")[1][:, :-1], bank.equations(d, "small")[0]
    )


def test_reject_wrong_starts_clocks_or_roles():
    d = design()
    for change in (
        {"query": -1},
        {"time": np.arange(2)},
        {"rho": 1.0},
        {"sd": 0.0},
        {"unit": np.inf},
        {"a": d.a + 1},
    ):
        with pytest.raises(ValueError):
            replace(d, **change)
    with pytest.raises(ValueError):
        bank.equations(d, "bad")
    with pytest.raises(ValueError):
        d.response(d.a[:, 0, :] + np.arange(3)[:, None], fitting=True)
    with pytest.raises(ValueError):
        bank.Bank.prepare(d, "broad").issue(np.ones(10))
