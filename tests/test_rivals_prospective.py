"""Known statistical laws are used only on simulated outcomes."""

import numpy as np
import pytest

from scripts.competing_hypotheses import prospective as testbed
from scripts.competing_hypotheses.proximity import Design, Point
from scripts.pathway_assessment import questions
from tests.test_rivals_proximity import trial


def test_exact_projected_likelihood_and_ties():
    d = trial().retain()
    g = testbed.compress(d)
    prior = testbed.masses(d, np.ones(len(d.points), bool))
    assert np.isclose(prior.sum(), 1) and prior[0] == 0.5
    rows = np.random.default_rng(40).normal(size=(13, 3))
    original = np.array([p.mean for p in d.points])
    # Three distinct nonzero mean differences span only two dimensions.
    # Keeping the extra direction is valid and must preserve likelihood ratios.
    assert g.shared == 0
    differences = np.unique(original.T, axis=1)
    q = np.linalg.qr(differences[:, np.any(differences != 0, axis=0)])[0]
    partial = rows @ q
    rest = np.maximum(0, np.sum(rows**2, axis=1) - np.sum(partial**2, axis=1))
    res = testbed.evidence(d, g, prior, 0.5, partial, rest)
    expected = np.column_stack(
        [
            np.log(prior[j]) - 0.5 * np.sum((rows - 2 * p.mean) ** 2, axis=1)
            for j, p in enumerate(d.points)
        ]
    )
    np.testing.assert_allclose(
        res.log_mass - res.log_mass[:, :1], expected - expected[:, :1], atol=1e-12
    )
    np.testing.assert_array_equal(res.survives[:, 0], res.survives[:, -1])
    assert res.aliases == g.aliases
    with pytest.raises(ValueError):
        testbed.evidence(d, g, prior, 0.0, partial, rest)


def test_no_information_is_not_evidence_for_both_hypotheses():
    x = Design(
        ("A",),
        tuple(
            Point(
                str(i), frozenset({"A"}) if i else frozenset(), np.zeros(10), True, {}
            )
            for i in range(2)
        ),
    )
    g = testbed.compress(x)
    assert g.directions.shape == (2, 0)
    e = testbed.evidence(
        x, g, np.array([0.5, 0.5]), 1.0, np.ones((10, 0)), np.zeros(10)
    )
    a = questions.summarize(e, {"A": (True, False)}).entire
    assert (a.status == "unresolved").all()
    np.testing.assert_allclose(a.conditional, 0.5)
    np.testing.assert_array_equal(a.lower, 0)
    np.testing.assert_array_equal(a.upper, 1)


def test_conjunction_error_when_added_truth_exactly_matches_reference():
    d = trial().retain()
    a, b = testbed.experiment(d, testbed.compress(d), 0.05, 1024, [145]).values()
    assert a["by_truth"]["added"]["whole"]["wrong_support"] > 100
    assert b["by_truth"]["added"]["whole"]["wrong_support"] == 0
    assert a["common_nonempty"] == b["common_nonempty"]
    assert b["common_nonempty"] == a["n"] - a["metrics"]["entire"]["no_survivor"]
    assert b["by_truth"]["reference"]["whole"]["unresolved"] > 410
    assert b["any_error"] < 20
    assert a["metrics"]["entire"]["brier_sum"] > b["metrics"]["entire"]["brier_sum"]
    with pytest.raises(ValueError):
        testbed.masses(d, np.ones((1,), bool))
