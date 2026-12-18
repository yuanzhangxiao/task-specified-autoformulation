"""Verify the finite hidden-state comparison against independent calculations."""

import json

import numpy as np
import pytest

from scripts import mechanism_controls as demo


def test_prior_and_joint_include_only_compatible_claims():
    models, prior = demo._bank()
    assert len(models) == len(np.unique(models, axis=0)) == 27
    assert prior.sum() == pytest.approx(1)
    truth = models[:, [0, 1, 3]].astype(bool)
    assert not np.any(truth[:, 2] & ~truth[:, 1])
    statements = np.array([[True, True, True], [True, False, True]])
    matches = (statements[:, None, :] == truth).all(axis=2)
    probabilities, joint = demo._claims(
        np.log(np.stack([prior, prior])), truth, statements, matches
    )
    # Saturation implies memory. Products assign mass to the impossible case.
    np.testing.assert_allclose(probabilities.prod(axis=1), [1 / 16, 1 / 16])
    np.testing.assert_allclose(joint, [1 / 8, 0])


def test_pulse_pair_ambiguity_and_correlated_gaussian_density():
    models = np.array([[0, 1, 0.5, 0], [0, 1, 0.5, 1], [0, 0.5, 0.5, 0]])
    a, b = (demo._means(models, height) for height in (1, 3))
    np.testing.assert_array_equal(a[0], a[1])
    np.testing.assert_array_equal(b[1], b[2])
    assert np.max(abs(b[0] - b[1])) > 1
    assert b[1, demo.TIME == 4].item() == pytest.approx(1.5 * (1 - np.exp(-1.5)))
    noise = 0.1 * np.sin(demo.TIME)
    ll = demo._log_likelihood(b, np.array([1]), noise[None, :])
    distance = np.abs(demo.TIME[:, None] - demo.TIME)
    covariance = demo.SIGMA**2 * np.exp(-distance / demo.LENGTH)
    residual = b[1] + noise - b
    expected = -0.5 * (residual @ np.linalg.solve(covariance, residual.T)).diagonal()
    np.testing.assert_allclose(ll[0], expected, atol=1e-11)


def test_sequential_odds_and_incomplete_bank_control():
    out = demo.simulate(draws=2000)
    assert json.loads(json.dumps(out, allow_nan=False)) == demo.simulate(draws=2000)
    assert out["max_sequential_error"] < 1e-10
    assert out["ambiguity"]["max_a_log_odds_change"] < 1e-10
    assert out["ambiguity"]["max_a_gap"] == 0 < out["ambiguity"]["min_b_gap"]
    scores = out["scores"]
    assert scores["combined"]["brier"] < scores["after_a"]["brier"]
    assert scores["after_a"]["brier"] < scores["statements"]["brier"]
    assertions = out["assertions"]
    assert assertions["all"]["wrong"]["n"] > assertions["consistent"]["wrong"]["n"]
    assert assertions["pooled"]["wrong"]["below_half"] > 0.8
    assert assertions["pooled"]["correct"]["below_half"] < 0.1
    assert out["missing"]["in_bank_flagged"] < 0.08
    assert out["missing"]["omitted_confident_unflagged"] > 0.4


def test_empty_observation_groups():
    with pytest.raises(ValueError, match="positive"):
        demo.simulate(draws=0)
    out = demo.simulate(seed=2, draws=1)
    assert out["missing"]["omitted_draws"] == 0
    assert out["missing"]["omitted_flagged"] is None
    assert json.dumps(out, allow_nan=False)
