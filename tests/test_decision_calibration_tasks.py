"""Checks for the independent synthetic search-policy calibration tasks."""

from math import isfinite

import numpy as np
import pytest

from scripts import decision_calibration_tasks as tasks


def test_reproduce_across_batch_boundaries_and_keep_paired_outcomes():
    n = tasks.BATCH_SIZE + 3
    rows = tasks.generate(172, n)
    assert tasks.generate(172, n - 1) == rows[:-1]
    assert tasks.generate(173, n) != rows
    assert {row["context"] for row in rows} == {"narrow", "wide"}
    for row in rows:
        assert set(row["fits"]) == {"simple", "extended"}
        for outcome in row["fits"].values():
            if outcome["check"] == "reject":
                assert outcome == {
                    "check": "reject",
                    "fit": "failed",
                    "selection": None,
                    "loss": None,
                }
            else:
                label = np.searchsorted(tasks.SELECTION_EDGES, outcome["selection"])
                assert outcome["fit"] == str(label)
                assert isfinite(outcome["loss"]) and outcome["loss"] >= 0
    assert tasks.generate(10, 0) == []
    for args in ((1, -1), (-1, 1), (True, 10)):
        with pytest.raises(ValueError, match="nonnegative integers"):
            tasks.generate(*args)


def readings(powers, rates, noise):
    x0 = np.tile(np.array([0.35, 1.2, 2.0])[None, :, None], (len(rates), 1, 1))
    ts = np.broadcast_to(2 * tasks.TIMES, (len(rates), 3, len(tasks.TIMES)))
    y = tasks._flow(
        x0, ts, np.array(rates)[:, None, None], np.array(powers)[:, None, None]
    )
    return tasks._Events(x0, ts, y + noise)


@pytest.mark.parametrize("power,other", [(1, 1.5), (1.5, 1)])
def test_certified_family_check_contains_true_k_and_excludes_wrong_power(power, other):
    rates = np.array([0.25, 0.55, 0.85])
    signs = np.tile([1, -1], 4)
    panel = readings([power] * len(rates), rates, signs * tasks.NOISE)
    lo, hi = tasks._bounds(panel, power)
    assert np.all((lo <= rates) & (rates <= hi))
    lo, hi = tasks._bounds(panel, other)
    assert np.all(lo > hi)
    # If a family is rejected, the other one can still be returned.
    assert all(
        o["fit"] == "failed" for o in tasks._evaluate(other, panel, panel, panel)
    )
    assert all(
        o["check"] == "open" for o in tasks._evaluate(power, panel, panel, panel)
    )


def test_forecast_measurements_cannot_change_check_fitting_or_selection_label():
    rates = np.array([0.29, 0.7])
    fitting = readings([1, 1], rates, 0)
    selection = readings([1, 1], rates, 0.005)
    forecast = readings([1, 1], rates, -0.007)
    zero = tasks._evaluate(1, fitting, selection, fitting)
    changed = tasks._evaluate(1, fitting, selection, forecast)
    for a, b in zip(zero, changed, strict=True):
        assert a["loss"] != b["loss"]
        assert {k: a[k] for k in ("check", "fit", "selection")} == {
            k: b[k] for k in ("check", "fit", "selection")
        }
