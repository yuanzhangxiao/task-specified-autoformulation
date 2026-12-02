"""Verify the two-schedule conditional assessment and its matched search budget."""

import numpy as np
import pytest

from scripts import check_t2_saturating_meal_capacity as trial


def synthetic():
    t = np.arange(181)
    y = 25 + 80 * np.exp(-(((t - 60) / 8) ** 2)) + 65 * np.exp(-(((t - 110) / 9) ** 2))
    exp = object.__new__(trial.SplitMeal)
    exp.t, exp.y = t, np.stack((y, y))
    exp.onsets = [0, 0]
    exp.peak_times = np.array([[60, 110]] * 2)
    exp.windows = [
        [np.flatnonzero(abs(t - p) <= 10) for p in pk] for pk in exp.peak_times
    ]
    exp.heights, exp.tolerance = exp.y[:, [60, 110]], [8, 8]
    exp.mid = [60 + np.argmin(y[60:111])] * 2
    exp.recovery = trial.previous.recovery_features(t, exp.y)
    return exp


def test_exact_extra_peak_metric_rejects_unmatched_maximum_and_recovery():
    exp = synthetic()
    assert trial.extra_prominence(exp, exp.y) == 0
    margins, drop = trial.required_margins(exp, exp.y)
    assert min(margins) > 0 and drop < 0.001
    pred = exp.y + 14 * np.exp(-(((exp.t - 18) / 3) ** 2))
    assert trial.extra_prominence(exp, pred) == pytest.approx(14, abs=0.01)
    assert trial.required_margins(exp, pred)[1] == pytest.approx(14, abs=0.01)
    pred[:, -1] += 8
    assert trial.extra_prominence(exp, pred) is None


def test_missing_or_reversed_peak_rejected_even_with_accurate_endpoint():
    exp = synthetic()
    pred = exp.y.copy()
    pred[:, 100:120] += 32 * np.exp(-(((exp.t[100:120] - 110) / 3) ** 2))
    assert trial.extra_prominence(exp, pred) is None
    pred = exp.y.copy()
    pred[:, 95:125] = 25
    assert trial.extra_prominence(exp, pred) is None


def test_unknown_arm_or_insufficient_budget_rejected():
    for arm, budget in (("linear", 30), ("unknown", 500)):
        with pytest.raises(ValueError, match="registered arm"):
            trial.search(synthetic(), [], arm, 1, budget)
