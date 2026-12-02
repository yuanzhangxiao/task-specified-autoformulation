"""Exercise finer-grid verdict changes and the link between forecasts and cases."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import check_t2_meal_peak_revision as audit
from tests.test_t2_first_response_profile import row as make_row


def test_shift_of_second_peak_is_visible_independently_of_the_dominant_peak():
    row = make_row()
    t = row["time"]
    first = 60 * np.exp(-(((t - 37) / 12) ** 2))
    second = 26 * np.exp(-(((t - 102) / 12) ** 2))
    row["targets"] = row["targets"] | {"I": 30 + first + second, "Gp": 100 + first}
    var = dict.fromkeys(row["targets"], 1.0)
    coarse = row["targets"]
    fine = coarse | {"I": 30 + first + np.roll(second, 15)}
    original, changed, diff = audit.compare_event(row, coarse, fine, var, None)
    assert original["paired_peaks"]["all_within_10"]
    assert changed["paired_peaks"]["all_within_10"]
    assert diff["prominent_peaks_min"]["refined"] == [37, 117]
    assert diff["changed_checks"] == {
        "split_peaks": [True, False],
        "late_change": [True, False],
        "all_prominent_peaks": [True, False],
        "all_checks_and_timing": [True, False],
        "ordered_peak_2": [True, False],
    }


def test_first_phase_and_fasting_flags_and_tampered_reference_curve():
    row = make_row()
    var = dict.fromkeys(row["targets"], 1)
    nominal = row["targets"]
    fine = nominal | {"I": nominal["I"] + 16.0 * (row["time"] == 15)}
    a, _, r = audit.compare_event(row, nominal, fine, var, None)
    assert r["changed_checks"]["first_window_pct_25"] == [True, False]
    with pytest.raises(AssertionError):
        audit.compare_event(
            row, nominal, fine, var, {"predictions": fine, "metrics": a}
        )
    with pytest.raises(ValueError, match="Recorded event metrics"):
        audit.compare_event(
            row, nominal, fine, var, {"predictions": nominal, "metrics": {}}
        )
    row["inputs"][audit.base.previous.scores.MEAL][:] = 0
    fine["I"] = nominal["I"] + 9
    _, _, result = audit.compare_event(row, nominal, fine, var, None)
    assert result["changed_checks"] == {"fasting": [True, False]}


def test_case_provenance_rejects_different_fold_or_forcing(tmp_path):
    row = {
        "trajectory_id": "x",
        "time": [0, 1],
        "inputs": {"meal": [0, 1]},
        "targets": {"I": [10, 11]},
    }
    sealed_write(
        tmp_path / "curves/omitted/x.json",
        {
            "inputs": {"event": "x", "choices": "abc", "fold": "fold0"},
            "value": {
                "time": row["time"],
                "inputs": row["inputs"],
                "observed": row["targets"],
                "fold": "fold0",
            },
        },
    )
    assert audit.load_case(tmp_path, "fold0", row, "abc")["inputs"] == row["inputs"]
    for fold, candidate in (
        ("fold1", row),
        ("fold0", row | {"inputs": {"meal": [1, 0]}}),
    ):
        with pytest.raises(ValueError, match="Omitted curve"):
            audit.load_case(tmp_path, fold, candidate, "abc")
