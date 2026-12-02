"""Verify independent scoring of recovery, peak height, and conditional forecasts."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import run_t2_peak_recovery_fit as trial
from tests.test_t2_meal_peak_revision import parent


def test_individual_peak_level_error_can_fail_with_perfect_timing_and_recovery():
    row, _ = parent("secretion")
    t = np.asarray(row["time"])
    # Separate two prominent maxima after the first meal with distinct heights.
    insulin = (
        20 + 90 * np.exp(-(((t - 43) / 7) ** 2)) + 60 * np.exp(-(((t - 75) / 5) ** 2))
    )
    glucose = 140 + 30 * np.exp(-(((t - 47) / 6) ** 2))
    row = row | {"targets": row["targets"] | {"I": insulin, "Gp": glucose}}
    scores = trial.old.prior.scores
    var = dict.fromkeys(row["targets"], 1.0)
    for shift in (0, -15):
        y = insulin + shift * np.exp(-(((t - 75) / 5) ** 2))
        p = row["targets"] | {"I": y}
        m = scores.measure(row, p, var)
        obs, detail = trial.recovery_details(m, row, y, "simulated")
        assert obs["peaks"] == [43, 75]
        assert (
            detail["peak_pass"] and detail["joint_timing"] and detail["recovery_pass"]
        )
        assert detail["height_pass"] == (shift == 0)
        assert detail["peak_recovery_pass"] == (shift == 0)
        assert detail["peak_height_errors"][1] == pytest.approx(shift)


def test_extra_peak_cannot_pass_height_or_combined_test_and_no_meal_is_unassessed():
    row, ep = parent("secretion")
    ep["mode"] = "routed"
    v = dict.fromkeys(ep["reference"]["scales"], 1.0)
    t = np.asarray(row["time"])
    extra = 40 * np.exp(-(((t - 65) / 3) ** 2))
    actual = 20 + 80 * np.exp(-(((t - 40) / 6) ** 2))
    row = row | {"targets": row["targets"] | {"I": actual}}
    p = row["targets"] | {"I": actual + extra}
    m = trial.old.prior.scores.measure(row, p, v)
    _, detail = trial.recovery_details(m, row, p["I"], "measured")
    assert detail["full_nmse"] is None
    assert detail["peak_height_errors"] == []
    assert detail["peak_pass"] is False and detail["height_pass"] is False
    fasting = deepcopy(row)
    fasting["inputs"][trial.old.prior.engine.base.ode.MEAL][:] = 0
    m = trial.old.prior.scores.measure(fasting, p, v)
    _, detail = trial.recovery_details(m, fasting, p["I"], "simulated")
    assert detail["height_pass"] is detail["peak_recovery_pass"] is None


def test_missing_or_changed_selected_fit_refused(tmp_path):
    with pytest.raises(ValueError, match="at least two"):
        trial.run(tmp_path, budget=1)
    with pytest.raises(FileNotFoundError):
        trial.read_winner(tmp_path, "fold1", "measured", "fast", "x")
    trial.sealed_write(tmp_path / "fits/fold1/measured-fast.json", {"value": {}})
    with pytest.raises(ValueError, match="Frozen fit changed"):
        trial.read_winner(tmp_path, "fold1", "measured", "fast", "x")
