"""Check the two-schedule peak and recovery feasibility diagnostic."""

import numpy as np
import pytest

from scripts import check_t2_peak_recovery_capacity as capacity


def test_recovery_interpolates_the_final_hour_and_requires_an_hour():
    time = np.array([0, 30, 50, 100])
    y = np.array([time, 2 * time])
    np.testing.assert_allclose(
        capacity.recovery_features(time, y), [[100, 60], [200, 120]]
    )
    with pytest.raises(ValueError, match="one hour"):
        capacity.recovery_features(time[:3], y[:, :3])


def test_two_event_lp_for_common_gains_distinguishes_empty_and_feasible():
    t = np.arange(121)
    spec = dict.fromkeys(("i_offset", "i_glucose", "i_meal"), (0, 0, 10))
    b = np.zeros((2, len(t)))
    x = np.stack((np.broadcast_to(t / 120, b.shape), b), axis=-1)
    y = 4 * x[..., 0]
    peak_times = [[30, 70], [30, 70]]
    feasible = capacity.recovery_lp(t, b, x, y, peak_times, [5, 5], 0, 0, spec)
    assert feasible is not None and feasible[2] == 0
    # A shared response cannot approximate final levels separated by 16 at ±5.
    y[1] += 16
    assert capacity.recovery_lp(t, b, x, y, peak_times, [5, 5], 0, 0, spec) is None


def test_necessary_peak_window_bound_excludes_all_gains_at_fixed_profile():
    t = np.arange(121)
    b = np.zeros((2, len(t)))
    x = np.zeros((*b.shape, 2))
    y = b.copy()
    y[:, 25] = 50
    spec = dict.fromkeys(("i_offset", "i_glucose", "i_meal"), (0, 0, 1))
    best = capacity.recovery_lp(t, b, x, y, [[25], [25]], [5, 5], 0, 0, spec)
    assert best[2] == pytest.approx(9)


def test_correct_timing_and_heights_can_fail_dominance_and_recovery():
    event = {
        "timing": True,
        "both_heights": True,
        "lag": 12,
        "observed_lag": -12,
        "endpoint_error": 5,
        "late_change_error": -5.001,
    }
    checks = capacity.verdict({"schedule": event})["schedule"]
    assert (
        checks["two_peaks_timed"]
        and checks["individual_heights"]
        and checks["final_level"]
    )
    assert not checks["dominant_lag"] and not checks["final_hour_change"]


def test_extra_peak_penalty_is_smooth_and_can_be_omitted_for_matching():
    # The lower curve has an extra early peak with prominence 12 on both meals.
    t = np.arange(121)
    actual = (
        25 + 80 * np.exp(-(((t - 45) / 6) ** 2)) + 60 * np.exp(-(((t - 85) / 6) ** 2))
    )
    study = object.__new__(capacity.Experiment)
    study.t = t
    study.y = np.array([actual, actual])
    study.peaks = np.array([[45, 85], [45, 85]])
    study.peak_times = study.peaks
    study.heights = study.y[:, [45, 85]]
    study.tolerance = [8, 8]
    study.onsets = [0, 0]
    study.recovery = capacity.recovery_features(t, study.y)
    forecast = study.y + 12 * np.exp(-(((t - 12) / 2) ** 2))
    pk, recovery, _ = study.violations(forecast)
    assert pk == pytest.approx(1.2, abs=1e-3) and recovery < 1e-8
    assert study.violations(forecast, penalize_extras=False)[0] < 1
