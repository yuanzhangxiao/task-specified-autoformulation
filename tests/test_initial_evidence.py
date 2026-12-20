"""Check the observation model independently of the candidate generator."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtri, softmax

from scripts import initial_evidence as initial
from scripts import start_uncertainty
from scripts.graph_release import design


@pytest.mark.parametrize("n,sources", [(7, 0), (7, 1), (9, 3), (5, 8)])
def test_posterior_uses_the_same_transformation_as_the_means(n, sources):
    rng = np.random.default_rng(531)
    b = rng.normal(size=(n, sources))
    sensor = rng.uniform(0.01, 1, n)
    c = np.diag(sensor**2) + b @ b.T
    w = initial.whiten(np.eye(n), sensor, b)
    np.testing.assert_allclose(w.T @ c @ w, np.eye(n), rtol=1e-10, atol=1e-10)
    p = np.log([0.1, 0.2, 0.7])
    m = rng.normal(size=(3, n))
    y = rng.normal(size=(4, n))
    labels = np.array([False, True, True])
    prior = initial.roster(m, p, sensor, b)
    scores = (
        np.array(
            [
                [start_uncertainty.log_score(row - mu, sensor, b) for mu in m]
                for row in y
            ]
        )
        + p
    )
    expected = softmax(scores, axis=1) @ labels
    actual = design.probabilities(prior, labels, initial.whiten(y, sensor, b))
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    a = rng.uniform(0.02, 10, n)
    rescaled = initial.roster(a * m, p, a * sensor, a[:, None] * b)
    np.testing.assert_allclose(rescaled.means, prior.means, rtol=1e-10, atol=1e-10)


def test_orthogonal_or_shared_uncertainty_cancels():
    known = initial.whiten([[1, -1]], [1, 1], np.zeros((2, 0)))
    shared = initial.whiten([[1, -1]], [1, 1], [[3], [3]])
    separate = initial.whiten([[1, -1]], [1, 1], 3 * np.eye(2))
    np.testing.assert_allclose(known, shared)
    np.testing.assert_allclose(known / np.sqrt(10), separate)


def test_no_different_effects_per_model_or_unusable_scales():
    with pytest.raises(ValueError):
        initial.whiten([[0, 1]], [1, 0], [[0], [0]])
    with pytest.raises(ValueError):
        initial.whiten([[0, 1]], [1, 1], [[[0], [0]], [[1], [2]]])
    with pytest.raises(ValueError):
        initial.whiten([[0, 1]], [1, 1], [[np.nan], [0]])
    with pytest.raises(ValueError):
        initial.roster([[1], [2]], [0], [1], [[1]])


def test_early_pulses_can_look_like_separate_starts(tmp_path, monkeypatch):
    experiment = initial.run(tmp_path)
    exact, shared, distinct = experiment["cases"]
    assert [c["decision"]["choice"] for c in experiment["cases"]] == [0, 0, 1]
    assert all(c["decision"]["regret_bound"] == 0 for c in experiment["cases"])
    assert exact["posterior_start_sd"] == 0 < shared["posterior_start_sd"]
    assert shared["posterior_start_sd"] < distinct["posterior_start_sd"]
    for a, b in zip(exact["alternatives"], shared["alternatives"], strict=True):
        assert a["distance"] == pytest.approx(b["distance"])
    cfg = experiment["settings"]
    t = np.arange(1, cfg["steps"] + 1)
    g = np.exp(-cfg["decay"] * t)
    d = exact["alternatives"][0]["distance"]
    expected = d / np.sqrt(1 + distinct["posterior_start_sd"] ** 2 * (g @ g))
    assert distinct["alternatives"][0]["distance"] == pytest.approx(expected)
    with pytest.raises(ValueError):
        initial.paired("unknown", **cfg)
    monkeypatch.setattr(initial, "paired", lambda *a, **kw: pytest.fail("recomputed"))
    assert initial.run(tmp_path) == experiment


def test_power_against_independent_draws_of_starts_and_sensor_errors():
    # Direct simulation in the original time coordinates, with dense GLS weights.
    cfg = {
        "decay": 0.07,
        "steps": 9,
        "delay": 6,
        "sensor_sd": 0.6,
        "prior_sd": 2.0,
        "amplitude": 0.4,
        "alpha": 0.05,
        "bins": 512,
    }
    result = initial.paired("separate", **cfg)
    t = np.arange(1, 10)
    g = np.exp(-cfg["decay"] * t)
    rng = np.random.default_rng(431)
    starts = rng.normal(size=(25000, 2)) * result["posterior_start_sd"]
    effects = np.kron(np.eye(2), g[:, None])
    noise = starts @ effects.T + cfg["sensor_sd"] * rng.normal(size=(len(starts), 18))
    cov = (
        cfg["sensor_sd"] ** 2 * np.eye(18)
        + result["posterior_start_sd"] ** 2 * effects @ effects.T
    )
    for r in result["alternatives"]:
        delta = t - r["pulse_after_reading"]
        h = cfg["amplitude"] * np.exp(-cfg["decay"] * delta) * (delta > 0)
        shift = np.r_[h, -h]
        w = np.linalg.solve(cov, shift)
        null = (noise @ w) / np.sqrt(w @ cov @ w)
        observed = null + shift @ w / np.sqrt(w @ cov @ w)
        critical = ndtri(1 - cfg["alpha"])
        assert abs(np.mean(null > critical) - cfg["alpha"]) < 0.008
        assert abs(np.mean(observed > critical) - r["positive_direction_power"]) < 0.012
