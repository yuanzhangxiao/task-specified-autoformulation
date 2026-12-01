"""Check selection, fallback and meal-event accounting for the compact T2 trial."""

import numpy as np
import pytest

from scripts import run_t2_compact_meal as trial


def score(ids, errors, passed=(), worst=5):
    nmse = float(np.mean(errors))
    return {
        "target_nmse": dict.fromkeys(("Gp", "I", "U"), nmse),
        "event_nmse": dict(zip(ids, errors, strict=True)),
        "nmse": nmse,
        "max_insulin_error": worst,
        "all_prominent_peaks": list(passed),
        "complete_with_peaks": list(passed),
        "meal_events": len(ids),
        "checks": {"split_peaks": {"matched": 0}, "rise": {"matched": len(passed)}},
    }


def test_smallest_full_qualifier_and_fit_error_cap():
    def cohort(ids):
        return {
            "parent": score(ids, [5, 4]),
            "bad_fit": score(ids, [2, 2], ids, worst=6),
            "small": score(ids, [2, 2], ids),
            "large": score(ids, [0.1, 0.1], ids),
        }

    decision = trial.select(
        cohort(["a", "b"]),
        cohort(["c", "d"]),
        {"parent": 0, "bad_fit": 2, "small": 8, "large": 16},
        limit=5,
    )
    assert decision["selection_status"] == "all_requirements_met"
    assert decision["selected"] == "small"
    assert decision["full_qualifiers"] == ["small", "large"]


def test_fallback_preserves_target_guard_and_uses_paired_events():
    def cohort(ids):
        return {
            "parent": score(ids, [15, 15]),
            "small": score(ids, [5, 0.1], ids[:1]),
            "large": score(ids, [1, 3], ids[:1]),
            "harms_U": score(ids, [0.1, 0.2], ids),
        }

    f, s = cohort(["a", "b"]), cohort(["c", "d"])
    s["harms_U"]["target_nmse"]["U"] = 16
    decision = trial.select(
        f, s, {"parent": 0, "large": 16, "small": 8, "harms_U": 4}, 5
    )
    assert decision["selection_status"] == "best_effort"
    assert decision["selected"] == "small"
    assert set(decision["finalists"]) == {"large", "small"}
    assert decision["guard_failures"]["harms_U"] == ["selection.U"]
    with pytest.raises(ValueError, match="matched selection"):
        trial.paired_se({"a": 0.2}, {"b": 0.2})


def test_secondary_peak_matters_even_with_one_meal():
    time = np.arange(181)
    insulin = 20.0 + 100 * np.exp(-((time - 35) / 3) ** 2)
    observed = {"I": insulin, "U": np.ones_like(time), "Gp": np.ones_like(time)}
    meal = np.zeros_like(time)
    meal[1:6] = 1
    row = {
        "targets": observed,
        "time": time.tolist(),
        "inputs": {trial.prior.base.MEAL: meal},
    }
    variances = dict.fromkeys(observed, 1.0)
    extra = 18 * np.exp(-((time - 75) / 3) ** 2)
    overfit = trial.measure(row, observed | {"I": insulin + extra}, variances)
    assert all(overfit["checks"].values())
    assert overfit["prominent_peaks"] == {"observed": [35], "forecast": [35, 75]}
    assert not overfit["complete_with_peaks"]
    exact = trial.measure(row, observed, variances)
    assert exact["complete_with_peaks"]
    fasting = trial.measure(
        row | {"inputs": {trial.prior.base.MEAL: meal * 0}}, observed, variances
    )
    assert fasting["complete_with_peaks"] is None
    pooled = trial.aggregate({"a": exact, "b": overfit, "c": fasting})
    assert pooled["meal_events"] == 2
    assert pooled["complete_with_peaks"] == ["a"]
    assert pooled["all_meal_checks_matched"] == ["a", "b"]
