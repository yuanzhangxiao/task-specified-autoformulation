"""Known-truth posterior calibration and coherent measurement bias."""

import json

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from scripts import discrepancy_calibration as dc
from scripts import discrepancy_controls as controls
from scripts import mechanism_controls as mc


def test_shared_law_is_integrated_once_after_both_events():
    bank, _ = mc._bank()
    means = np.stack([mc._means(bank[:3], x)[:, 1:] for x in (1, 3)], axis=1)
    observations = np.random.default_rng(23).normal(0, 0.1, (2, 2, 2, 64))
    # Use distinct axis sizes for models and draws to catch transposition.
    law_ids = np.array([2, 7])
    noise = 0.125
    result = controls._likelihoods(means, observations, law_ids, noise)
    residuals = observations[:, :, None] - means
    log_density = []
    for law in controls.LAWS:
        dist = multivariate_normal(cov=dc.covariance(mc.TIME, law, noise))
        log_density.append(dist.logpdf(residuals))
    density = np.stack(log_density, axis=-1)
    summed = density.sum(axis=-2)
    expected = logsumexp(summed, axis=-1) - np.log(len(controls.LAWS))
    np.testing.assert_allclose(result["mixture"], expected[0])
    np.testing.assert_allclose(result["omitted_effect"], expected[1])
    independent = logsumexp(density[0], axis=-1) - np.log(len(controls.LAWS))
    assert not np.allclose(independent.sum(axis=-1), expected[0])
    for j, idx in enumerate(law_ids):
        np.testing.assert_allclose(result["oracle"][j], summed[0, j, :, idx])
        variance = noise**2 + controls.LAWS[idx].sd ** 2
        expected_iid = -0.5 * np.square(residuals[0, j]).sum(axis=(1, 2)) / variance
        np.testing.assert_allclose(result["iid"][j], expected_iid)


def test_coherent_bias_is_observationally_identical_to_opposite_direct_switch():
    bank, _ = mc._bank()
    rival = controls._rivals(bank)
    np.testing.assert_array_equal(bank[rival, 1:], bank[:, 1:])
    np.testing.assert_array_equal(bank[rival, 0], (bank[:, 0] == 0).astype(float))
    for amp in controls.AMPLITUDES:
        u = amp * ((mc.TIME >= 1) & (mc.TIME < 4))
        shift = np.outer(bank[rival, 0] - bank[:, 0], u)
        np.testing.assert_allclose(
            mc._means(bank, amp) + shift, mc._means(bank[rival], amp), atol=1e-12
        )


def test_calibration_counts_both_directions_and_clusters_by_draw():
    p = np.array([[0.99, 0.01], [0.99, 0.01]])
    truth = np.array([[True, False], [False, True]])
    result = controls._reliability(p, truth)
    assert result["count"] == 4 and result["wrong"] == 2
    assert result["predicted_error"] == pytest.approx(0.01)
    assert result["realized_error"] == 0.5
    assert result["gap_se"] == pytest.approx(0.5)
    assert controls._reliability(p, truth, positive_only=True)["count"] == 2
    empty = controls._reliability(np.full_like(p, 0.5), truth)
    assert empty["count"] == 0 and empty["gap_se"] is None
    assert empty["realized_error"] is empty["predicted_error"] is None


def test_known_truth_replay_and_omitted_readout_stress():
    report = controls.simulate(seed=65, draws=512)
    assert report["models"] == 27 and report["design"]["samples_per_event"] == 64
    assert [r["noise_sd"] for r in report["settings"]] == [0, 0.125]
    for row in report["settings"]:
        scores = row["scores"]
        assert scores["statements"] == report["settings"][0]["scores"]["statements"]
        for metric in ("brier", "joint_brier"):
            assert scores["mixture"][metric] < scores["iid"][metric]
            assert scores["oracle"][metric] < scores["statements"][metric]
        assert scores["iid"]["confident"]["realized_error"] > 0.01
        assert scores["mixture"]["confident"]["realized_error"] < 0.01
        direct = row["omitted_effect"]["by_claim"]["direct"]
        assert direct["count"] > 480 and direct["realized_error"] > 0.95
    assert json.loads(json.dumps(report, allow_nan=False)) == controls.simulate(65, 512)


def test_positive_draws_and_single_draw_output():
    for draws in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="positive"):
            controls.simulate(3, draws)
    single = controls.simulate(3, 1)
    assert single["settings"][0]["scores"]["mixture"]["confident"]["gap_se"] is None
    assert json.dumps(single, allow_nan=False)
