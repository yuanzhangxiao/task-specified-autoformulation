"""Posterior identities, scientific units, and the absence of evidence."""

from dataclasses import replace
from math import log, sqrt

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from scripts.probabilistic_assessment import posterior as p

PRIOR = p.Prior((0.5, 0.25, 0.25), 1.0, 0.5)
EMPTY = p.Energy.measure(np.empty(0), np.empty((0, 0)))


@pytest.mark.parametrize("k", [1, 3])
def test_vs_marginal_multivariate_normal(k):
    w = np.array([2.2, -0.5, 4])
    d = np.array([3, -4, 0]) / 5.0
    proj = np.outer(d, d) if k == 1 else np.eye(3)
    x = np.array([w @ proj @ w])
    actual = p.Slab.integrate(x, k, 3, 0.4, 0.8, 0.5)
    terms = []
    for s in p.MULTIPLIERS:
        cov = np.eye(3) + (s * 0.8 / 0.4) ** 2 * 3 / (2 * k) * proj
        terms.append(
            multivariate_normal.logpdf(w, cov=cov)
            - multivariate_normal.logpdf(w, cov=np.eye(3))
        )
    assert actual.log_bf == pytest.approx(logsumexp(terms) - log(len(terms)))
    assert 0 < actual.tail < 1


def test_identity_and_design_support():
    x = p.Energy.measure(np.array([1.5, 0.5]), np.array([[1.0, 0]]))
    assert all(v is None for v in p.assess(EMPTY, EMPTY, 1, PRIOR)["central"].values())
    partial = p.assess(x, EMPTY, 1, PRIOR)["central"]
    assert partial["effect"] == pytest.approx(1 - partial["none"])
    assert partial["material_history"] is None and partial["history"] is None
    assert partial["current_only"] is None
    with pytest.raises(ValueError):
        p.Energy.measure(np.ones(2), np.array([[1.0, 1.0]]))


def test_ordering_threshold_and_scale():
    x = p.Energy.measure(np.array([1.5, -1.0]), np.array([[1.0, 0]]))
    z = p.Energy.measure(np.array([3.5, 0.0]), np.array([[1.0, 1]]) / sqrt(2))
    r = p.assess(x, z, 1.0, PRIOR)
    unit = p.assess(x, z, 100, replace(PRIOR, scale=100, delta=50))
    assert unit["central"] == pytest.approx(r["central"])
    assert p.assess(z, x, 1.0, PRIOR)["central"] != r["central"]
    for method in ["central", "spherical"]:
        q = r[method]
        assert sum(q[k] for k in p.KEYS[:3]) == pytest.approx(1)
        assert 0 < q["material_history"] < q["history"] < q["effect"] < 1
        assert q["material_history"] <= q["material"] <= q["effect"]
        assert (
            q["material"]
            < p.assess(x, z, 1.0, replace(PRIOR, delta=0.1))[method]["material"]
        )
        for k in p.KEYS:
            assert r["sensitivity"]["low"][k] - 1e-14 <= q[k]
            assert q[k] <= r["sensitivity"]["high"][k] + 1e-14
    duplicate = p.Energy.measure(np.array([1.5, -1.0]), np.array([[1.0, 0], [-1.0, 0]]))
    assert p.assess(duplicate, z, 1.0, PRIOR)["central"] == pytest.approx(r["central"])


def test_posterior_for_independent_active_blocks():
    x = p.Factor(log(2), 0.25, 0.1)
    z = p.Factor(log(5), 0.5, 0.1)
    q = p.update(np.array([1, 1, 1]), x, z)
    assert q == pytest.approx(np.array([1, 2, 10, 12, 3 + 5 * 0.75, 5]) / 13)
    assert p.mixture([p.Slab(-1000, 0.5)], [1], 0.1).log_bf == pytest.approx(log(0.1))
    with pytest.raises(ValueError):
        p.mixture([p.Slab(0, 0.1)], [-1], 0.1)


def test_validation_and_extreme_data():
    assert (
        p.Prior.read({"masses": [0.5, 0.25, 0.25], "scale": 1, "delta": 0.5}) == PRIOR
    )
    for bad in [[0, 1, 0], [0.5, 0.5], [True, 1, 1], [0.3, 0.3, 0.3]]:
        with pytest.raises(ValueError):
            p.Prior.read({"masses": bad, "scale": 1, "delta": 0.5})
    with pytest.raises(ValueError):
        replace(PRIOR, delta=0)
    with pytest.raises(ValueError):
        p.assess(EMPTY, EMPTY, 0, PRIOR)
    x = p.Energy.measure(np.full(20, 30.0), np.empty((0, 20)))
    r = p.assess(x, x, 1, PRIOR)
    assert r["central"] == r["spherical"]
    assert r["central"]["history"] == pytest.approx(1)
    with pytest.raises(ArithmeticError):
        p.assess(replace(x, norm2=1.1e8), x, 1, PRIOR)
