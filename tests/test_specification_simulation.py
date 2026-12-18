"""Check projected ODE evidence against direct integration of a shared gain."""

import json

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal

from scripts.specification_simulation import _evidence, _statistics, simulate


def test_contrast_matches_joint_gaussian_on_offset_free_differences():
    time = np.array([0.0, 0.4, 1.1, 2.4])
    a = np.array([0, 0.2, 0.5, 0.1])
    b = np.array([0, 0.4, 0.2, 0.6])
    ya = np.array([2.1, 2.3, 2.6, 1.8])
    yb = np.array([-4.2, -3.6, -3.8, -3.5])
    sigma, length = 0.3, 1.2
    evidence = _evidence(
        _statistics(time, a, ya[:, None], sigma, length),
        _statistics(time, b, yb[:, None], sigma, length),
    )

    # First differences also eliminate an arbitrary offset. Integrating a
    # shared standard normal gain adds a rank-one covariance across both events.
    cov = sigma**2 * np.exp(-np.abs(time[:, None] - time[None, :]) / length)
    diff = np.diff(np.eye(len(time)), axis=0)
    event = diff @ cov @ diff.T
    null = block_diag(event, event)
    response = np.r_[np.diff(a), np.diff(b)]
    active = null + np.outer(response, response)
    data = np.r_[np.diff(ya), np.diff(yb)]
    expected = multivariate_normal.logpdf(data, cov=active) - (
        multivariate_normal.logpdf(data, cov=null)
    )
    assert evidence["AB"][0] == pytest.approx(expected, abs=1e-12)
    assert (evidence["A"] + evidence["B_given_A"])[0] == pytest.approx(
        expected, abs=1e-12
    )


def test_simulated_calibration_and_correlated_noise_control():
    result = simulate(draws=5000)
    assert json.loads(json.dumps(result, allow_nan=False)) == simulate(draws=5000)
    assert result["max_log_bf_error"] < 1e-11
    metrics = result["metrics"]
    for score in ("brier", "log_loss"):
        assert metrics["claim_AB"][score] < metrics["claim_A"][score]
        assert metrics["claim_A"][score] < metrics["claim_only"][score]
        assert metrics["claim_AB"][score] < metrics["AB"][score]
        assert metrics["claim_AB"][score] < metrics["claim_AB_iid"][score]
    bins = metrics["claim_AB"]["calibration"]
    assert sum(row["n"] for row in bins) == result["draws"]
    assert bins[-1]["observed"] == pytest.approx(bins[-1]["predicted"], abs=0.03)
    support = result["null_support"]
    for name in ("AB", "B_given_A"):
        assert support[name] < 1 / support["threshold"] < support[name + "_iid"]


def test_empty_run_and_no_null_draws():
    with pytest.raises(ValueError, match="positive"):
        simulate(draws=0)
    support = simulate(seed=2, draws=1)["null_support"]
    assert support["n"] == 0 and support["AB"] is None


def test_model_probabilities_are_updated_on_a():
    from scripts.specification_simulation import mixture, rate_panel

    # Two rates. Sharp and conflicting support in the two events should
    # not be treated as support for two independently chosen dynamics.
    high = np.array([[10.0], [0]])
    info = np.ones_like(high)
    result = mixture((high, info), (high[::-1], info))
    assert result["A"] > 20 and result["B_given_A"] < 0
    np.testing.assert_allclose(result["A"] + result["B_given_A"], result["AB"])
    panel = rate_panel(draws=1000)
    assert len(panel["rates"]) == 24
    assert panel["max_log_bf_error"] < 1e-10
    rates = panel["metrics"]
    assert rates["both_paths"]["false_support"] < 0.05
    assert rates["missing_direct"]["false_support"] > 0.1
