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
