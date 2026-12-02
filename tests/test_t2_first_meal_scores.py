"""First-pulse scores isolate pulse one and exclude infused events from fasting."""

import numpy as np
import pytest

from scripts import t2_first_meal_scores as metrics


def _row(rate, insulin, infusion=None):
    time = np.arange(0, 181, 10, dtype=float)
    return {
        "time": time,
        "inputs": {
            metrics.MEAL: rate,
            metrics.INFUSION: (np.zeros_like(time) if infusion is None else infusion),
        },
        "targets": {"Gp": 1 + time, "U": np.ones_like(time), "I": insulin},
    }


def test_two_pulses_measured_before_second_onset_and_rounded_dose_group():
    time = np.arange(0, 181, 10)
    rate = 3.0 * (time == 20) + 4.0 * (time == 80)
    insulin = 10.0 + 50 * (time == 40) + 300 * (time == 90)
    row = _row(rate, insulin)
    pred = row["targets"] | {"I": insulin - 5.0 * (time == 40)}
    m = metrics.measure(row, pred, dict.fromkeys(pred, 1))
    first = m["first_meal"]
    assert first == {
        "dose_g": 30,
        "onset": 10,
        "end": 70,
        "observed_rise": 50,
        "predicted_rise": 45,
        "tolerance": 5,
        "signed_error": -5,
        "abs_error": 5,
        "passed": True,
    }
    assert m["observed"]["rise"] == 300
    summary = metrics.summarize({"sample": row}, {"sample": m})
    assert summary["all"]["first_meal"]["by_first_dose"]["30"]["matched"] == 1


def test_irregular_grid_includes_interpolated_cutoff():
    time = [0, 20, 40, 110, 130, 160]
    assert metrics.first_meal_window(time, [0, 1, 0, 0, 0, 0])["end"] == 120
    assert metrics._rise(time, [5, 5, 5, 5, 15, 100], 0, 120) == 5
    with pytest.raises(ValueError, match="nonnegative"):
        metrics.first_meal_window(time, [0, 1, -5, 0, 0, 0])


def test_fasting_threshold_uses_late_samples_and_excludes_infusion():
    time = np.arange(0, 181, 10, dtype=float)
    row = _row(time * 0, time * 0 + 10)
    infused = _row(time * 0, time * 0 + 10, infusion=time > 50)
    pred = row["targets"] | {"I": row["targets"]["I"] + 6 * (time >= 120)}
    var = dict.fromkeys(pred, 1)
    m = metrics.measure(row, pred, var)
    assert m["first_meal"] is None
    assert m["fasting"]["last_hour_insulin_rmse"] == 6
    assert m["fasting"]["end_signed_error"] == 6
    n = metrics.measure(infused, pred, var)
    assert n["fasting"] is None
    agg = metrics.summarize(
        {"fasting": row, "infused": infused}, {"fasting": m, "infused": n}
    )["all"]
    assert agg["fasting"]["event_count"] == 1
    assert agg["fasting"]["last_hour_rmse_failures"] == ["fasting"]
    assert agg["first_meal"] == {
        "applicable": 0,
        "matched": 0,
        "mae": None,
        "by_first_dose": {},
    }
