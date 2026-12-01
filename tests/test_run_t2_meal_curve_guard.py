"""Check per-sample scoring, fitting cap and the target-protected selection."""

from copy import deepcopy

import pytest

from scripts import run_t2_meal_curve_guard as run


def test_all_sample_maximum_includes_start_and_nonmeal_events():
    y = {"Gp": [1, 2, 4], "I": [3, 2, 4], "U": [4, 2, 2]}
    row = {
        "time": [0, 30, 60],
        "targets": y,
        "inputs": {run.capacity.prior.base.MEAL: [0, 0, 0]},
    }
    var = dict.fromkeys(y, 1)
    early = run.measure(row, y | {"I": [13, 2, 4]}, var)
    late = run.measure(row, y | {"I": [3, 11, 4]}, var)
    summary = run.aggregate({"train_000": early, "train_001": late})
    assert early["nmse"] == 0 and early["max_insulin_error"] == 10
    assert summary["max_insulin_event"] == "train_000"
    assert summary["max_insulin_time"] == 0
    assert late["max_insulin_time"] == 30


def test_guard_is_panel_relative_and_covers_fixed_and_augmented_laws():
    good = {n: {"max_insulin_error": 1.5} for n in ("fixed96", *run.NEW)}
    assert run.check_cap(good) == 1.5
    for n in run.NEW:
        with pytest.raises(ValueError, match="exceeds"):
            run.check_cap(good | {n: {"max_insulin_error": 1.51}})


def test_new_selector_uses_unchanged_shape_priorities_and_guard():
    basic = {
        "meal_events": 2,
        "late_events": 2,
        "target_nmse": {"Gp": 1.0, "I": 1.0, "U": 1.0},
        "nmse": 1.0,
        "all_meal_checks_matched": [],
        "checks": {"timing": {"matched": 0}},
        "rise_mae": 1.0,
        "peak_time_mae_min": 1.0,
        "late_change_mae": 1.0,
    }
    fit = {n: deepcopy(basic) for n in run.NAME_MAP.values()}
    select = deepcopy(fit)
    select["guarded96"]["all_meal_checks_matched"] = ["train_001"]
    result = run.select({"fit": fit, "selection": select}, 1)
    assert result["selected"] == "guarded96" and result["shape_only"] == "guarded96"
    select["guarded96"]["target_nmse"]["U"] = 2.0
    assert run.select({"fit": fit, "selection": select}, 1)["selected"] == "parent"
