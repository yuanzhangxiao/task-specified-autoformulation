import numpy as np
import pytest

from scripts.t2_meal_forecast_metrics import (
    event_metrics,
    selection_score,
    summarize_events,
)


def example(meal):
    time = np.array([0, 20, 40, 95, 115, 140])
    y = np.array([10, 11, 19, 15, 15, 18])
    p = np.array([10, 12, 16, 16, 21, 14])
    return event_metrics(
        time,
        meal,
        dict.fromkeys(("Gp", "I", "U"), y),
        dict.fromkeys(("Gp", "I", "U"), p),
        dict.fromkeys(("Gp", "I", "U"), 4),
    )


def test_peak_and_interpolated_late_rise_are_measured_in_physical_units():
    row = example([0, 0, 1, 0, 1, 0])
    assert row["meal_count"] == 2
    assert row["onset_min"] == 20
    assert row["observed"]["peak_time_min"] == 20
    assert row["peak_time_error_min"] == 75
    assert row["observed"]["rise"] == 8
    assert row["rise_error"] == 1
    # The final 60-minute window starts at t=80, between measurements.
    assert row["late_change_error"] == pytest.approx(
        14 - 16 - (18 - np.interp(80, [40, 95], [19, 15]))
    )


def test_controls_contribute_to_nmse_only_and_use_positive_training_variances():
    control = example([0] * 6)
    meal = example([0, 1, 0, 0, 0, 0])
    res = summarize_events([control, meal])
    assert res["meal_events"] == res["late_events"] == 1
    assert res["events"] == 2
    assert res["nmse"] == pytest.approx((1 + 9 + 1 + 36 + 16) / 5 / 4)
    assert res["rise_mae"] == abs(meal["rise_error"])
    assert selection_score(res, 2) > 0
    with pytest.raises(ValueError):
        selection_score(summarize_events([control]), 2)
    with pytest.raises(ValueError):
        selection_score(res, 0)


def test_short_meal_event_keeps_timing_but_has_no_late_window():
    row = example([0, 0, 0, 0, 0, 1])
    assert row["peak_time_error_min"] is not None
    assert row["late_change_error"] is None
    with pytest.raises(ValueError, match="meal rate"):
        example([0, 0, -1, 0, 0, 0])
