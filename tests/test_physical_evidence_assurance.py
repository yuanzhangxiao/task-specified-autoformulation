import numpy as np
import pytest
from scipy.stats import ncx2

from scripts.physical_evidence import assurance, bayes, decision
from scripts.physical_evidence.budget_study import interval
from scripts.physical_evidence.geometry import Instrument, Panel, Policy, Space


def test_geometry_of_posterior_centers():
    d = np.array([0.0, 2.0, 0.003, 5.0])
    s = np.array([1.0, 0.1, 0.15, 0.2])
    for upper in (True, False):
        result = assurance.radii(7, d, s, 0.001, upper=upper)
        assert ncx2.cdf((result / s) ** 2, 7, (d / s) ** 2) == pytest.approx(
            np.full(4, 0.999 if upper else 0.001)
        )
        large = assurance.radii(7, np.array([10000.0]), 1.0, 0.01, upper=upper)
        assert bool(large[0] > 10000) == upper


def test_certify_minimum_and_abstain_on_ambiguity():
    x = np.linspace(-1, 1, 24)
    q = np.cos(x)
    p = Panel((Space.affine("proposed", x), Space.affine("rival", q)))
    mix = bayes.centered_prior(np.array([x, q]), 0.0, 1.0)
    policy = Policy(0.1, 0.05 / 9, 0.95)
    proof = assurance.bracket(p, mix, x, Instrument(0.1), policy, 0.9, 8)
    assert proof["first_possible"] == proof["first_sufficient"] == 2
    assert proof["previous_ceiling"] < 0.9
    assert proof["basis"] == "projections"
    assert (
        assurance.bracket(p, mix, q, Instrument(0.1), policy, 0.9, 8)["first_possible"]
        is None
    )
    assert (
        assurance.bracket(p, mix, x, Instrument(0.1, 1.0), policy, 0.9, 8)[
            "first_sufficient"
        ]
        is None
    )
    sd = 0.1 / np.sqrt(2)
    sim = x + sd * np.random.default_rng(144).normal(size=(2000, len(x)))
    assert decision.evaluate(p, mix, sim, sd, policy).endorse.mean() > 0.90


def test_outside_mass_requires_more_than_nominal_and_bounds_agree():
    x = np.linspace(-1, 1, 24)
    q = np.cos(x)
    p = Panel((Space.affine("x", x), Space.affine("q", q)))
    m = bayes.centered_prior(np.array([x, q]), 0.0, 1.0)
    device = Instrument(0.1)
    rule = Policy(0.1, 0.05 / 9, 0.95, contamination=0.01)
    b = assurance.bracket(p, m, x, device, rule, 0.9, 20)
    assert 2 < b["first_possible"] <= b["first_sufficient"] <= 20
    sd = device.effective(b["first_possible"] - 1)
    noise = np.random.default_rng(42).normal(size=(1000, 24))
    y = x + sd * noise
    actual = decision.evaluate(p, m, y, sd, rule).robust_endorse.mean()
    assert actual < assurance.robust_ceiling(p, m, x, sd, rule) + 0.05
    assert interval(0, 4096, 0.0001)[1] < 0.01
    assert interval(4096, 4096, 0.0001)[0] > 0.99


def test_anchor_preserves_same_center_dependence():
    x = np.linspace(-1, 1, 24)
    q = np.cos(x)
    p = Panel((Space.affine("x", x), Space.affine("q", q)))
    mixture = bayes.centered_prior(np.array([x, q]), 0.0, 1.0)
    u = np.sin(x * 15)
    dev = p.spaces[0].residual(u)
    y = x + 0.054 * dev / np.sqrt(np.mean(dev**2)) + 0.041
    rule = Policy(0.1, 0.05 / 9, 0.95)
    b = assurance.bracket(p, mixture, y, Instrument(0.1), rule, 0.9, 10)
    assert b["first_sufficient"] == b["first_possible"] == 4
    assert b["basis"] == "shared_center"
    sim = y + 0.05 * np.random.default_rng(173).normal(size=(2000, 24))
    assert decision.evaluate(p, mixture, sim, 0.05, rule).endorse.mean() > 0.90


def test_planning_checks_the_observation_domain_including_noise_and_prior():
    x = np.linspace(-1, 1, 24)
    q = np.cos(x)
    p = Panel((Space.affine("x", x), Space.affine("q", q)))
    rule = Policy(0.1, 0.05 / 9, 0.95)
    s = 0.1 / np.sqrt(2)
    huge = (1e10 * s - s / 10) * x
    near = 0.1 * (q - q.mean()) / q.std()
    for mean, prior, sd in (
        (huge, bayes.centered_prior(np.array([huge, q]), 0.0, 1.0), 0.1),
        (x, bayes.centered_prior(np.array([2e4 + x, 2e4 + q]), 2e4, 1.0), 0.1),
        (x, bayes.centered_prior(np.array([x, near]), 0.0, 0.0008), 0.0005),
    ):
        with pytest.raises(ArithmeticError):
            assurance.bracket(p, prior, mean, Instrument(sd), rule, 0.90, 8)


def test_signed_component_inequality_cannot_ignore_low_weight_vertices():
    mix = bayes.Mixture(np.eye(2), np.ones(2), np.array([[0.2, 0.8], [0.995, 0.005]]))
    policy = Policy(0.1, 0.05, 0.95)
    assert not assurance._supports(
        mix, np.array([1.0, 0.0]), np.zeros(2), np.zeros(2), 0.0, policy
    )
    assert assurance._supports(
        mix,
        np.array([1.0, 0.0]),
        np.array([-1.0, -20.0]),
        np.array([0.0, -10.0]),
        0.0,
        policy,
    )
