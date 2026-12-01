"""Integrity and shape definitions for the combined training-only forecast report."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import report_t2_meal_recovery_constraints as report


def test_join_requires_identical_comparison_parents():
    common = {
        "event": "train_000",
        "time": [0, 1],
        "role": "full",
        "fold": "full",
        "observed": {},
        "inputs": {},
        "variances": {},
    }
    pred = {"I": [20, 22]}
    earlier = common | {
        "predictions": {
            "parent": pred,
            "selected": pred,
            "protected_pulse_recovery": pred,
        }
    }
    new = common | {"predictions": {"parent": pred, "fixed96": pred}}
    assert report.combine(new, earlier)["predictions"]["pulse"] == pred
    with pytest.raises(ValueError, match="Different fold"):
        report.combine(new, earlier | {"fold": "fold1"})
    wrong = deepcopy(earlier)
    wrong["predictions"]["parent"]["I"][0] = 25
    with pytest.raises(ValueError, match="Different reference model"):
        report.combine(new, wrong)


def test_dominant_peak_uses_postmeal_window_and_earliest_tie():
    t = np.array([0, 10, 20, 50, 80, 100])
    obs = np.array([80, 3, 6, 6, 4, 3])
    pred = np.array([90, 2, 4, 7, 5, 5])
    r = report.target_errors(t, obs, pred, 10)
    assert r["timing_min"] == 30
    assert r["rise"] == 2
    assert r["end"] == 2
    assert r["late_change"] == pytest.approx(2.0)
    # Interpolating (pred-obs) between t=20 (-2) and t=50 (+1) gives zero at 40.
    assert report.target_errors(t, obs, pred, 80)["late_change"] is None


def test_worst_knot_keeps_error_sign_and_actual_time():
    def curve(t, obs, pred):
        return {
            "time": t,
            "observed": {"I": obs},
            "predictions": {"candidate": {"I": pred}},
        }

    data = {
        "a": curve([0, 1, 9], [100, 6, 30], [0, 6, 7]),
        "b": curve([0, 1, 9], [2, 0, 12], [2, 5, 5]),
    }
    assert report.worst_knot(data, "candidate") == {
        "event": "a",
        "time": 9,
        "index": 2,
        "measured": 30,
        "predicted": 7,
        "error": -23,
        "absolute_error": 23,
    }
