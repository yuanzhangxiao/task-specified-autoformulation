"""Guard-report comparisons use the same omitted schedules and observed curves."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import report_t2_meal_curve_guard as report
from tests.test_report_t2_meal_history_revision import toy_receipt


def test_guard_report_finds_errors_between_registered_feature_times():
    pair = {k: toy_receipt(k, "full") for k in ("train_003", "train_015")}
    normal = pair["train_003"]
    normal["predictions"]["selected"] = deepcopy(normal["observed"])
    normal["predictions"]["selected"]["I"][58] += 27
    full = report.audit(pair, "selected", "all")
    meal = report.audit(pair, "selected", "meal_only")
    assert full["event_count"] == 2 and meal["event_count"] == 1
    assert full["worst"]["time"] == 58 and meal["worst"]["absolute_error"] == 27
    assert full["median_event_max"] == pytest.approx(np.median([0, 27]))
    with pytest.raises(ValueError, match="Unknown training-event cohort"):
        report.audit(pair, "selected", "test")
