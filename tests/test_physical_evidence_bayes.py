import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from scripts.physical_evidence import bayes
from scripts.physical_evidence.geometry import Panel, Policy, Space


def setup():
    # In this example the two calibration residuals are independent coordinates.
    p = Panel(
        (
            Space("target", np.array([[1.0], [0.0]])),
            Space("other", np.array([[0.0], [1.0]])),
        )
    )
    rule = Policy(0.3, 0.05, 0.95, contamination=0.01)
    centers = np.array([[1.0, 0.0], [0.0, 0.8]])
    prior = bayes.centered_prior(centers, 0.0, 1.0)
    return p, rule, prior


def test_integrated_bounds_include_exact_joint_for_all_weights():
    panel, rule, prior = setup()
    y = np.array([0.55, 0.3])
    sd = 0.20
    r = bayes.update(panel, prior, y, sd, rule)
    p = bayes.prior_bounds(panel, prior, rule)
    cut = math.sqrt(2) * rule.tolerance

    def joint(m, t):
        inside = norm.cdf((cut - m) / t) - norm.cdf((-cut - m) / t)
        return (1 - inside[0]) * inside[1]

    a, v = prior.centers, prior.scales
    z = np.prod(norm.pdf(y, a, np.hypot(v, sd)[:, None]) / norm.pdf(0, 0, sd), axis=1)
    v2 = 1 / (1 / v**2 + 1 / sd**2)
    m = v2[:, None] * (y / sd**2 + a / v[:, None] ** 2)
    terms = np.array([joint(c, math.sqrt(var)) for c, var in zip(m, v2, strict=True)])
    base = np.array([joint(c, t) for c, t in zip(a, v, strict=True)])
    for i, w in enumerate(prior.weights):
        assert w @ z == pytest.approx(np.exp(r.log_evidence[0, i]))
        assert p.lower[i] - 1e-12 <= w @ base <= p.upper[i] + 1e-12
        exact = (w * z) @ terms / (w @ z)
        assert r.probability.lower[0, i] <= exact <= r.probability.upper[0, i]
        assert exact <= prior.ceiling(panel, sd, rule)
    assert prior.weights[:, :2].sum(axis=1) == pytest.approx([0.1, 0.5, 0.9])


def test_rotated_residuals_are_dependent():
    panel, rule, _ = setup()
    p = Panel((panel.spaces[0], Space("oblique", np.ones((2, 1)) / np.sqrt(2))))
    mean = np.array([0.45, 0.05])
    bounds = bayes.component_probabilities(p, mean, 0.25, rule)
    t = math.sqrt(2) * rule.tolerance

    def density(y):
        return norm.pdf(y, 0.05, 0.25) * (
            norm.cdf(y - 2 * 0.3, 0.45, 0.25) + norm.sf(y + 2 * 0.3, 0.45, 0.25)
        )

    truth = quad(density, -t, t)[0]
    assert bounds.lower[0] <= truth <= bounds.upper[0]
    assert abs(np.prod(bounds.components) - truth) > 1e-3


def test_adversarial_mass_is_sharp_and_aliases_cannot_sneak_in():
    p, rule, prior = setup()
    y = np.array([[0.7, 0.1], [1.0, 0.8], [1.0, 0.0]])
    r = bayes.update(p, prior, y, 0.15, rule)
    for i, row in enumerate(y):
        adversary = p.nearest_failure(row, rule)
        assert r.log_bad[i] == pytest.approx(
            -np.sum((row - adversary) ** 2) / (2 * 0.15**2)
        )
        z = np.exp(r.log_evidence[i])
        lo = r.probability.lower[i]
        assert r.robust[i] == pytest.approx(
            0.99 * z * lo / (0.99 * z + 0.01 * np.exp(r.log_bad[i]))
        )
        for j, eps in enumerate(r.mass_limit[i]):
            if eps > 0:
                assert bayes.contaminated_lower(
                    lo[j], r.log_bad[i] - r.log_evidence[i, j], eps
                ) == pytest.approx(rule.threshold)
    with pytest.raises(ValueError, match="unseparated"):
        bayes.update(
            Panel((p.spaces[0], Space("alias", p.spaces[0].u))), prior, y, 0.15, rule
        )


def test_relative_preference_does_not_mean_adequacy():
    p, rule, _ = setup()
    m = bayes.Mixture(np.eye(2), np.full(2, 0.3), np.array([[0.5, 0.5]]))
    y = np.array([10.0, 4.0])
    assert (y[0] - y[1]) / (0.05**2 + 0.3**2) > 50
    assert bayes.update(p, m, y, 0.05, rule).probability.upper[0, 0] < 1e-6
    with pytest.raises(ValueError):
        bayes.Mixture(np.eye(2), np.ones(2), np.ones((2, 2)))
    with pytest.raises(ValueError):
        bayes.centered_prior(np.eye(2), 0, 0)
    with pytest.raises(ValueError):
        bayes.update(p, m, y, 0, rule)
