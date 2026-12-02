"""Check first-window shape and boundary maxima on synthetic meal observations."""

import numpy as np
import pytest

from scripts import t2_first_response_profile as profile


def row():
    t = np.arange(161)
    meal = np.zeros(161)
    meal[[1, 2, 61, 62]] = 2
    return {
        "time": t,
        "trajectory_id": "train_000",
        "inputs": {profile.previous.MEAL: meal, profile.previous.INFUSION: 0 * t},
        "targets": {"Gp": 100 + 0 * t, "I": 20 + t, "U": 2 + 0 * t},
    }


def test_boundary_and_early_late_points():
    r = row()
    var = dict.fromkeys(r["targets"], 1)
    sc = profile.measure(r, r["targets"], var)
    p = sc["first_profile"]
    assert p["phase_times"] == p["observed_rises"] == [15, 30, 45, 60]
    assert p["all_passed"]
    assert p["observed_peak"] == {
        "earliest": 60,
        "latest": 60,
        "maximizing_samples": 1,
        "boundary": True,
    }
    # Same maximum magnitude, late forecast is flat from minute 30 onward.
    fake = r["targets"] | {"I": 20 + np.minimum(2 * r["time"], 60)}
    wrong = profile.measure(r, fake, var)
    pp = wrong["first_profile"]
    assert wrong["first_meal"]["passed"]
    assert (
        pp["predicted_peak"]["earliest"] == 30 and pp["predicted_peak"]["latest"] == 60
    )
    assert pp["peak_time_error_min"] == -30
    assert not pp["early_passed"] and not pp["late_passed"] and not pp["all_passed"]
    summary = profile.summarize({"train_000": r}, {"train_000": wrong})
    assert summary["meal_only"]["first_profile"]["amplitude_and_peak_time_passed"] == 0


def test_interpolates_and_rejects_out_of_horizon():
    time = [1, 4, 6]
    np.testing.assert_allclose(
        profile.sampled_rises(time, [6, 12, 16], 1, profile.phase_times(1, 6)),
        [2.5, 5, 7.5, 10],
    )
    with pytest.raises(ValueError, match="inside"):
        profile.sampled_rises(time, [6, 12, 16], 1, np.array([8]))
    with pytest.raises(ValueError, match="positive"):
        profile.phase_times(5, 5)


def test_fasting_event_has_no_phase_gate():
    r = row()
    r["inputs"][profile.previous.MEAL][:] = 0
    s = profile.measure(r, r["targets"], dict.fromkeys(r["targets"], 1))
    assert s["first_profile"] is None
    g = profile.summarize({"train_000": r}, {"train_000": s})["all"]["first_profile"]
    assert g["applicable"] == 0 and g["early_mae"] is None
