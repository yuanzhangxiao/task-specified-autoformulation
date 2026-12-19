"""Structural sensitivity must not turn tied labels into independent evidence."""

import numpy as np
import pytest

from scripts.graph_release import aliases as a
from scripts.graph_release.topology import Fact

X, Y = Fact("x", "o"), Fact("y", "o")
BAN = a.bayes.Claim(forbidden=frozenset({X}))
EITHER = a.bayes.Claim(required=(frozenset({X, Y}),))


def test_exact_role_restricted_classes_and_sensitivity():
    design = [
        {
            "inputs": {"x": [1.0, 2.0], "y": [1.0, 2.0]},
            "auxiliaries": {"z": [1.0, 2.0]},
            "covariates": {},
        }
    ]
    aliases = a.interchangeable(design)
    assert aliases == (("x", "y"),)
    assert not a.interchangeable(
        [*design, design[0] | {"inputs": {"x": [1.0, 2.0], "y": [1.0, 2.01]}}]
    )
    with pytest.raises(ValueError):
        a.interchangeable([design[0] | {"targets": {}}])
    graphs = [frozenset(), frozenset({X}), frozenset({X, Y})]
    labels = a.bounds(BAN, graphs, aliases)
    assert labels.complete and labels.lower.tolist() == [True, False, False]
    assert labels.upper.all()
    with pytest.raises(ValueError):
        a.bounds(BAN, graphs, (("x", "z"), ("z", "y")))
    capped = a.bounds(EITHER, graphs, aliases, budget=1)
    assert not capped.complete and not capped.lower.any()
    exact = a.bounds(EITHER, graphs, aliases)
    assert exact.complete and np.array_equal(exact.lower, exact.upper)
    q = a.posterior(np.array([0.2, 0.1, 0.6]), np.array([0.1]), labels)
    assert q["lower"][0] == 0.2 and q["upper"][0] == pytest.approx(1.0)
    assert q["worst_brier_regret"][0] == pytest.approx(0.16)
    assert a.reported(q["lower"], 0.8)[0] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        a.reported(q["upper"], 1.0)


def test_joint_bound_uses_one_assignment_and_correctly_includes_unknown_mass():
    joint = a.bayes.Claim(required=(frozenset({X}), frozenset({Y})))
    labels = a.bounds(joint, [frozenset({X}), frozenset({Y})], (("x", "y"),))
    assert not labels.upper.any()
    q = a.posterior(np.array([[0.3, 0.5], [0.1, 0.9]]), np.array([0.2, 0.0]), labels)
    np.testing.assert_allclose(q["upper"], [0.2, 0.0])
    with pytest.raises(ValueError):
        a.posterior(np.array([0.9, 0.6]), np.array([0.1]), labels)


def test_identical_forecasts_can_carry_different_labels():
    mix = a.projection.Mixture(
        np.array([[0.0, 1.0], [0.0, 1.0]]), np.log([0.2, 0.8]), np.ones(2)
    )
    named, out, within = a.weights(mix, np.array([4.0, 2.0]), 2)
    np.testing.assert_allclose(named, within)
    np.testing.assert_allclose(within[0], [0.2, 0.8])
    assert out[0] == 0.0
    with pytest.raises(ValueError):
        a.weights(mix, np.array([4.0, 2.0]), 0)
