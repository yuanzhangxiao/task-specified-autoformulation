"""Validate analytic pair envelopes independently of the forecast code."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from scripts.graph_release import projection, risk


def oracle(mu, weight, label):
    def f(x):
        a = weight * norm.pdf(x - mu)
        return float(a[label].sum() * a[~label].sum() / max(a.sum(), 1e-300))

    return quad(f, -18, 18, epsabs=1e-13)[0]


def mixture(mu, w):
    return projection.Mixture(mu[:, None], np.log(w), np.ones(len(w)))


@pytest.mark.parametrize("p", [0.01, 0.5, 0.87])
@pytest.mark.parametrize("d", [0.0, 0.1, 1.8, 7.0])
def test_exact_pair_quadrature_and_tightening(p, d):
    w = np.array([p, 1 - p])
    x = np.array([0, d])
    t = np.array([False, True])
    exact = oracle(x, w, t)
    a, b = risk.pair(risk.Grid.make(128), *w, d)
    c, e = risk.pair(risk.Grid.make(4096), *w, d)
    assert a - 1e-12 <= c <= exact + 1e-12
    assert b + 1e-12 >= e >= exact - 1e-12
    assert e - c < 0.001 and e <= p * (1 - p) + 1e-14
    r = risk.bounds(mixture(x, w), ~t, bins=4096)
    assert r["lower_brier"] == pytest.approx(c)
    assert r["upper_brier"] == pytest.approx(e)


def test_overlapping_mixtures_with_discrete_aliases_and_unequal_weights():
    mu = np.array([-6.0, 0.2, 0.2, 1.1, -6.0, 0.0, 2.1])
    w = np.array([0.25, 0.07, 0.08, 0.10, 0.20, 0.17, 0.13])
    t = np.arange(7) < 4
    r = risk.bounds(mixture(mu, w), t)
    assert r["distinct_forecasts_by_side"] == [3, 3]
    assert r["minimax_binary_error_floor"] == 0.5
    assert 0.1 <= r["lower_brier"] <= oracle(mu, w, t) <= r["upper_brier"]
    assert 0 <= r["fraction_resolved_lower"] <= r["fraction_resolved_upper"] <= 1


def test_identical_class_distributions_leave_all_prior_risk():
    m = mixture(np.array([-2.0, 5.0, -2.0, 5.0]), np.array([0.15, 0.35, 0.15, 0.35]))
    r = risk.bounds(m, np.array([True, True, False, False]))
    assert r["lower_brier"] == pytest.approx(0.25)
    assert r["fraction_resolved_upper"] < 1e-12
    assert risk.bounds(m, np.zeros(4, bool)) == {"status": "missing_comparison"}
    with pytest.raises(ValueError):
        risk.bounds(m, np.ones(4, int))
    with pytest.raises(ValueError):
        risk.bounds(
            projection.Mixture(m.means, m.log_weights, m.sd + 1), np.ones(4, bool)
        )
    with pytest.raises(ValueError):
        risk.pair(risk.Grid.make(64), 0.5, 0.5, -3.0)
    assert risk.pair(risk.Grid.make(64), 0.5, 0.5, 100.0)[1] <= 1e-290


def test_transport_beats_independent_pairing_and_failure_falls_back(monkeypatch):
    from types import SimpleNamespace

    f = np.array([0.5, 0.5])
    eye = np.eye(2)
    assert risk._couple(f, f, eye) == pytest.approx(1.0)
    monkeypatch.setattr(
        risk, "linprog", lambda *a, **kw: SimpleNamespace(success=False)
    )
    assert risk._couple(f, f, eye) == 0.5
