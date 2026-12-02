"""Verify separate peak height, timing and whole-curve diagnostics."""

import numpy as np
import pytest

from scripts import refine_t2_split_peak_capacity as study
from tests.test_t2_meal_peak_revision import parent


def curves():
    row, _ = parent("secretion")
    t = np.asarray(row["time"])
    a = 75 * np.exp(-(((t - 35) / 8) ** 2))
    b = 100 * np.exp(-(((t - 76) / 9) ** 2))
    row["targets"]["I"] = 20 + a + b
    return row, a, b


def test_height_witness_and_full_peak_lists_are_scored_separately():
    r, a, b = curves()
    truth = study.event_metrics(r, r["targets"]["I"])
    smaller = study.event_metrics(r, 20 + 0.6 * a + 0.6 * b)
    missed = study.event_metrics(r, 20 + a)
    flat = study.event_metrics(r, np.full_like(a, 20))
    assert truth["both_heights"] and truth["timing"] and truth["rmse"] == 0
    assert truth["forecast_heights"] == truth["observed_heights"]
    assert smaller["timing"] and not smaller["both_heights"]
    assert not missed["timing"] and not flat["timing"]
    scores = [study.rank({"x": m}) for m in (truth, smaller, missed, flat)]
    assert scores == sorted(scores)
    with pytest.raises(ValueError, match="observed"):
        study.event_metrics(r | {"targets": r["targets"] | {"I": 20 + a}}, 20 + a + b)
