"""Validate the prospective order check against the null and simulated draws."""

import numpy as np
import pytest
from scipy.special import ndtr

from scripts.benchmark_order_power import anticipate


def test_boundary_and_direction():
    t = np.arange(11)
    low = t * 0.0
    high = low.copy()
    high[0] = 1.0
    p = anticipate(t, low, high, sigma=0.1, alpha=0.025)
    assert p.post_start_count == 10
    assert p.probability_of_rejection == pytest.approx(1 - (1 - 0.025 / 10) ** 10)
    assert p.probability_of_rejection < 0.025
    high[1:] = 0.15
    assert (
        anticipate(t, low, high, sigma=0.1, alpha=0.025).probability_of_rejection
        < p.probability_of_rejection
    )
    high[-1] = -1
    sparse = anticipate(t, low, high, sigma=0.1, alpha=0.025, stride=21)
    assert sparse.post_start_count == 1 and sparse.smallest_true_gap == -1
    assert sparse.probability_of_rejection == pytest.approx(
        ndtr((sparse.gap_cutoff + 1) / (0.1 * np.sqrt(2)))
    )


def test_power_matches_simulation_and_changes_with_sampling():
    t = np.arange(6)
    high = np.array([1.0, 0.1, 0.1, -0.37, 0.1, 0.1])
    p = anticipate(t, t * 0.0, high, sigma=0.1, alpha=0.025)
    rng = np.random.default_rng(571)
    a, b = rng.normal(0, 0.1, (2, 60000, 5))
    simulated = np.any(high[1:] + a - b < p.gap_cutoff, axis=1).mean()
    assert abs(simulated - p.probability_of_rejection) < 0.008
    sparse = anticipate(t, t * 0.0, high, sigma=0.1, alpha=0.025, stride=2)
    assert sparse.post_start_count == 3 and sparse.smallest_true_gap == 0.1
    assert sparse.probability_of_rejection < 0.025 < p.probability_of_rejection


def test_reject_misaligned_or_impossible_design():
    kwargs = {
        "time": [0, 1],
        "lower": [0, 0],
        "higher": [1, 1],
        "sigma": 0.03,
        "alpha": 0.025,
    }
    for change in [
        {"time": [0, 0]},
        {"lower": [0]},
        {"higher": [0, 1]},
        {"sigma": 0},
        {"alpha": 1.0},
        {"stride": True},
        {"lower": [0, np.nan]},
    ]:
        with pytest.raises(ValueError):
            anticipate(**(kwargs | change))
