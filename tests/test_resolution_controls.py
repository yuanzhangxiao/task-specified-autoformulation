"""Independent checks on nested Gaussian likelihoods and lag stress controls."""

import json

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from scripts import resolution_controls as sim


def test_readouts_are_causal_and_condition_on_initial_observation():
    times = np.array([2.0, 2.25, 2.75, 6.0])
    z = np.array([1.0, 3.0, -2.0, 5.0])
    now, lagged, smoothed = sim._readouts(times, z)
    np.testing.assert_array_equal(now, z[1:])
    np.testing.assert_array_equal(lagged, z[:-1])
    assert smoothed[0] == pytest.approx(1.0)
    tau = 4 * sim.LAG_FRACTION
    expected = 3 - 2 * np.exp(-0.5 / tau)
    assert smoothed[1] == pytest.approx(expected)
    assert smoothed[2] == pytest.approx(-2 + (expected + 2) * np.exp(-3.25 / tau))
    changed = z.copy()
    changed[-1] = 100.0
    np.testing.assert_array_equal(sim._readouts(times, changed)[1:], [lagged, smoothed])
    with pytest.raises(ValueError):
        sim._readouts(times[::-1], z)
    with pytest.raises(ValueError):
        sim._readouts(times, z[:-1])


@pytest.mark.parametrize("name", ["level", "means", "windows", "full"])
def test_projected_shared_law_against_direct_gaussian_density(name):
    rng = np.random.default_rng(115)
    time = np.linspace(0, 3, 17)
    projection = sim._projections(time, 2)[name]
    covariances = np.stack([np.eye(16), 0.6 * np.eye(16) + 0.3])
    means = rng.normal(size=(3, 2, 2, 16))
    evidence = rng.normal(size=(4, 2, 16))
    terms = sim._terms(projection, covariances, means)
    actual = sim._marginal(terms, evidence, 2)
    assert actual.shape == (4, 3, 2)
    densities = []
    difference = evidence[:, None, None] - means
    projected = difference.reshape(-1, 32) @ projection.T
    for c in covariances:
        cov = projection @ np.kron(np.eye(2), c) @ projection.T
        densities.append(multivariate_normal.logpdf(projected, cov=cov))
    expected = logsumexp(densities, axis=0).reshape(4, 3, 2) - np.log(2)
    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_agreement_retains_only_same_direction_confidence():
    p = np.array([[0.95, 0.01, 0.96, 0.91, 0.96]])
    q = np.array([[0.99, 0.05, 0.02, 0.96, 0.80]])
    truth = np.array([[True, True, False, True, True]])
    s = sim._guard(p, q, truth)
    assert (s["count"], s["wrong"]) == (2, 1)
    assert s["predicted_error"] == pytest.approx(0.03)
    assert s["coverage"] == 0.4
    assert sim._guard(1 - q, q, truth)["realized_error"] is None


def test_paired_stress_controls_and_opportunity_cost():
    out = sim.simulate(seed=321, draws=1024)
    assert json.loads(json.dumps(out, allow_nan=False)) == sim.simulate(321, 1024)
    all_rows = out["scenarios"]
    assert set(all_rows) == set(sim.SCENARIOS)
    for row in all_rows.values():
        scores = row["scores"]
        for score in scores.values():
            assert score["improvement"] == pytest.approx(
                scores["full"]["brier"] - score["brier"]
            )
            assert score["improvement_se"] >= 0.0
        assert row["guard"]["count"] <= scores["windows"]["confident"]["count"]
        assert row["guard"]["count"] <= scores["full"]["confident"]["count"]
    assert all_rows["matched"]["scores"]["windows"]["improvement"] < 0
    for key in ("smoothed", "delayed"):
        row = all_rows[key]
        assert row["scores"]["windows"]["improvement"] > 0.1
        assert row["scores"]["extended"]["brier"] < 0.05
        assert (
            row["guard"]["realized_error"]
            < row["scores"]["full"]["confident"]["realized_error"]
        )
    for score in all_rows["confounded"]["scores"].values():
        assert score["by_claim"]["direct"]["realized_error"] > 0.85


def test_invalid_draws_and_single_realization():
    for n in (0, -1, True, 0.5):
        with pytest.raises(ValueError):
            sim.simulate(2, n)
    row = sim.simulate(3, 1)["scenarios"]["matched"]
    assert row["scores"]["full"]["improvement_se"] is None
    assert json.dumps(row, allow_nan=False)
