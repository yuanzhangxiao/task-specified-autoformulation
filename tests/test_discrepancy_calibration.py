"""Calibration checks against enumeration, historical forms and data boundaries."""

from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp, softmax
from scipy.stats import multivariate_normal, norm

from scripts import discrepancy_calibration as dc
from scripts.run_discrepancy_calibration import noiseless


@pytest.mark.parametrize("noise", [0.0, 0.15])
def test_joint_forecast_by_enumeration(noise):
    """Each output has a shared law, each event an independent amplitude."""
    time = np.array([0.0, 1.0, 2.1, 3.0])
    xs = np.random.default_rng(11).normal(size=(3, 3, 2, 2)) * 0.3
    laws = (dc.Law("exp", 0.2, 0.4), dc.Law("matern32", 0.3, 0.1))
    family = dc.Family(laws, ((0.8, 0.3), (1.3, 0.7)))
    prior = np.log([0.2, 0.8])
    labels = np.array([[True, True], [True, False]])
    times = [time] * len(xs)
    actual = dc.assess(times, list(xs), labels, {"a": prior}, family, noise_sd=noise)[
        "a"
    ]

    # Direct integration over the two laws in each of the two outputs.
    def direct(indices):
        vectors = []
        for h in product(laws, repeat=2):
            total = prior.copy() - np.log(4)
            for j in indices:
                for i, law in enumerate(h):
                    terms = []
                    for factor, p in family.amplitudes:
                        alt = dc.Law(law.kernel, law.length, law.sd * factor)
                        cov = dc.covariance(time, alt, noise)
                        terms.append(
                            np.log(p)
                            + multivariate_normal.logpdf(xs[j, :, i, :].T, cov=cov)
                        )
                    total += logsumexp(terms, axis=0)
            vectors.append(total)
        v = logsumexp(vectors, axis=0)
        return softmax(v)[0], logsumexp(v)

    p, score = direct(range(3))
    assert actual["all_once"] == pytest.approx([p, 1, p])
    for j, check in enumerate(actual["checks"]):
        q, base = direct([i for i in range(3) if i != j])
        assert check["before"] == pytest.approx([q, 1, q])
        assert check["log_score"] == pytest.approx((score - base) / 6)
    dense = dc.resolution_check(
        times, xs, labels, prior, family, noise_sd=noise, stride=1
    )
    assert dense["all_once"] == pytest.approx(actual["all_once"])
    assert dense["log_odds"][0] is None
    assert dense["log_odds"][1] == pytest.approx(np.log(p / (1 - p)), rel=1e-5)


def test_dense_and_sparse_odds_compare_the_same_two_hypotheses():
    t = np.arange(5.0)
    e = np.array([[0.0, 20.0], [2.0, 0.0], [0.0, 20.0], [2.0, 0.0]])[:, None, :]

    def odds(step):
        x = dc.resolution_check(
            [t],
            [e],
            np.array([[True], [False]]),
            np.log([0.5, 0.5]),
            dc.Family((dc.Law("exp", 0.25, 0.0),)),
            noise_sd=0.25,
            stride=step,
        )
        return x["log_odds"][0]

    assert odds(2) < 0
    assert odds(1) - odds(2) == pytest.approx(20.0**2 / 0.25**2)


def test_unseen_outcome_cannot_change_predictive_weights_or_width():
    t = [np.arange(5.0)] * 3
    xs = np.random.default_rng(82).normal(size=(3, 4, 1, 2)) * 0.05
    labels = np.eye(2, dtype=bool)

    def run():
        return dc.assess(
            t,
            xs,
            labels,
            {"x": np.log([0.5, 0.5])},
            dc.families()["varying"],
            noise_sd=0.0,
        )["x"]["checks"][0]

    start = run()
    xs[0] += 4
    revised = run()
    assert revised["before"] == start["before"]
    for key in ("mean_width", "mean_discrepancy_sd"):
        assert revised["outputs"][0][key] == pytest.approx(start["outputs"][0][key])
    assert revised["log_score"] < start["log_score"]
    assert revised["outputs"][0]["mean_covered"] is False


def test_identical_predictions_leave_odds_unchanged_and_interval_known():
    t = np.array([0.0, 1.0, 2.0])
    law = dc.Law("exp", 0.1, 0.1)
    y = np.zeros((2, 1, 2))
    run = dc.assess(
        [t, t],
        [y, y],
        np.eye(2, dtype=bool),
        {"a": np.log([0.25, 0.75])},
        dc.Family((law,)),
        noise_sd=0.2,
    )["a"]
    assert run["all_once"] == pytest.approx([0.0, 0.25, 0.75])
    row = run["checks"][0]["outputs"][0]
    assert row["mean_pit"] == pytest.approx(0.5)
    width = 2 * norm.ppf(0.95) * np.sqrt(dc.covariance(t, law, 0.2).mean())
    assert row["mean_width"] == pytest.approx(width)
    assert row["mean_interval_score"] == pytest.approx(width)
    assert row["point_coverage"] == pytest.approx(1.0)


def test_rescaling_time_units_is_invisible_and_no_jitter():
    t = np.array([1.0, 1.2, 2, 4.0])
    law = dc.Law("exp", 0.2, 0.25)
    np.testing.assert_allclose(
        dc.covariance(t, law, 0.1), dc.covariance(t * 60, law, 0.1)
    )
    np.testing.assert_allclose(
        dc.covariance(t, dc.Law("exp", 1.0, 0.0), 0.5), np.eye(3) * 0.25
    )
    with pytest.raises(ValueError):
        dc.covariance(t, dc.Law("exp", 0.2, 0.0), 0.0)
    with pytest.raises(ValueError):
        dc.covariance(t[::-1], law, 0.0)
    with pytest.raises(ValueError):
        dc.log_laws(t, np.full(3, np.nan), laws=(law,), noise_sd=0.1)
    with pytest.raises(ValueError):
        dc.Family((law,), ((1.0, 0.8),))


@pytest.mark.parametrize("value", [None, True, False, -1, 0.1, "0"])
def test_no_default_measurement_law(value):
    spec = {"noise_sd_fraction": 0, "initial_observation_noise": 0.0}
    assert noiseless(spec) == 0.0
    with pytest.raises(ValueError):
        noiseless({})
    for field in spec:
        with pytest.raises(ValueError):
            noiseless(spec | {field: value})


def test_no_self_calibration_or_incompatible_shapes():
    family = dc.families()["shared"]
    t = np.arange(4.0)
    x = np.ones((3, 1, 2))
    labels = np.eye(2, dtype=bool)
    priors = {"m": np.log([0.5, 0.5])}
    with pytest.raises(ValueError):
        dc.assess([t], [x], labels, priors, family, noise_sd=0.0)
    with pytest.raises(ValueError):
        dc.assess([t, t], [x, x[:-1]], labels, priors, family, noise_sd=0.0)
    with pytest.raises(ValueError):
        dc.resolution_check(
            [t], [x], labels, priors["m"], family, noise_sd=0.0, stride=0
        )
    with pytest.raises(ValueError):
        dc.posterior(np.zeros(2), np.ones((1, 1, 2, 1)))
