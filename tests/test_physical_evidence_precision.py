"""Adversarial cases from Orion's independent check of the first kernel."""

import numpy as np
import pytest

from scripts.physical_evidence import bayes, decision
from scripts.physical_evidence.geometry import Panel, Policy, Space


def test_large_offset_cannot_break_exact_alias_or_unlock_pilot():
    x = np.tile([-1.0, 1.0], 12)
    p = Panel((Space.affine("a", x), Space.affine("b", x + 2**24)))
    assert p.blockage == "unseparated_spaces:b"
    q = np.array([0.0, 1.0, 1.0])
    pilot = np.column_stack([q, q + 2**24])
    other = pilot.copy()
    other[0, 1] += 1
    with pytest.raises(ValueError, match="identify"):
        decision.calibrate(pilot, q, other)
    np.testing.assert_allclose(
        decision.calibrate(pilot, q, pilot).prediction, q, atol=1e-14
    )


def test_component_replication_never_inflates_confidence():
    x = np.linspace(-1, 1, 24)
    p = Panel((Space.affine("T", x), Space.affine("R", np.cos(x))))
    rule = Policy(0.1, 0.05 / 9, 0.95)

    def run(n, delta):
        prior = bayes.Mixture(
            np.tile(x + delta, (n, 1)), np.ones(n), np.full((1, n), 1 / n)
        )
        return bayes.update(p, prior, x, 0.1, rule).probability.lower.item()

    assert run(2, 1000) == pytest.approx(run(1, 1000), abs=1e-12)
    for k in (1, 2, 4):
        with pytest.raises(ArithmeticError):
            run(k, 1e8)


@pytest.mark.parametrize(("alpha", "q"), [(1e-17, 0.95), (0.05, 1 - 1e-13)])
def test_policy_precision_limits(alpha, q):
    with pytest.raises(ValueError):
        Policy(0.1, alpha, q)


def test_extreme_units_preserve_decision_and_power():
    from scripts.physical_evidence import design
    from scripts.physical_evidence.geometry import Instrument

    x = np.tile([-1.0, 1.0, 1.0, -1.0], 6)
    proxy = np.arange(24)
    p = Panel((Space.affine("z", x), Space.affine("r", proxy)))
    for scale in (1.0, 2.0**-536, 2.0**536):
        y = scale * (x + 0.125 * np.tile([1.0, -1.0], 12))
        prior = bayes.centered_prior(scale * np.array([x, proxy]), 0.0, scale)
        rule = Policy(0.1 * scale, 0.05 / 9, 0.95, contamination=0.01)
        sd = 0.0125 * scale
        assert p.distances(y)[0, 0] / scale == pytest.approx(0.125)
        assert decision.clean(p, y, rule)["status"] == "misses_tolerance"
        assert decision.assessment(p, prior, y, sd, rule)["status"] == "unresolved"
        plan = design.plan(p, prior, y, Instrument(sd), 1, rule)
        assert plan.combined_upper < 1e-6
        assert prior.ceiling(p, sd, rule) > 0.99
        assert bayes.update(p, prior, scale * x, sd, rule).mass_limit.max() < 1.0


def test_nearest_witness_preserves_small_nonzero_residual():
    p = Panel((Space("x", np.eye(3)[:, 0:1]), Space("y", np.eye(3)[:, 1:2])))
    y = np.array([1e12, 0, 0.4])
    z = p.nearest_failure(y, Policy(0.5, 0.05, 0.95))
    assert np.linalg.norm(y - z) == pytest.approx(0.5 * np.sqrt(3) - 0.4)
    assert p.distances(z)[0, 0] == pytest.approx(0.5)


def test_approximate_raw_basis_is_repaired_prior_to_projection():
    a = np.repeat(np.eye(8), 8, axis=0) / np.sqrt(8)
    b = a @ (np.eye(8) + 4e-11 * np.ones((8, 8)))
    p = Panel((Space("a", a), Space("b", b)))
    assert p.blockage == "unseparated_spaces:b"
    assert np.max(p.distances(np.full(64, 1e10))) < 1e-4
