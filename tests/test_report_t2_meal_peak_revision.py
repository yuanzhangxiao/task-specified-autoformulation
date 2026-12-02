"""Cover the training-only report, two-target plot and integration audit links."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_t2_meal_peak_revision as report


def test_figures_include_both_targets_for_all_meal_schedules(tmp_path):
    t = np.arange(20.0)
    signals = {"Gp": 100 + t, "I": t**0.5}
    curves = {
        key: {
            "time": t,
            "inputs": {report.MEAL: np.r_[np.ones(5), np.zeros(15)]},
            "observed": signals,
            "predictions": {f"secretion_{m}": signals for m in ("control", "routed")},
        }
        for key in report.EXAMPLES
    }
    pic = tmp_path / "forecasts.png"
    report.figure(curves, "secretion", pic)
    assert pic.read_bytes().startswith(b"\x89PNG")
    assert "1.10" in report.acceptance_table()
    assert "prominence" in report.acceptance_table()


def test_summary_rejects_different_decision_lock_before_reading_curves(tmp_path):
    plan = sealed_write(tmp_path / "plan.json", {"x": "frozen"})["artifact_sha256"]
    choices = sealed_write(tmp_path / "choices.json", {"plan": plan, "decisions": {}})
    sealed_write(
        tmp_path / "summary.json",
        {
            "official_validation_accessed": False,
            "test_accessed": False,
            "plan": plan,
            "choices": choices["artifact_sha256"],
            "decisions": {"fold0": {"artifact_sha256": "different"}},
        },
    )
    with pytest.raises(ValueError, match="locked"):
        report.render(tmp_path)


def test_grid_is_optional_and_must_belong_to_the_report(tmp_path):
    assert report.integration_audit(tmp_path, "source") == ""
    sealed_write(
        tmp_path / "grid.json",
        {
            "summary": "source",
            "counts": {
                "omitted_event_arms_with_flips": 1,
                "omitted_event_arms": 2,
                "selection_event_arms_with_flips": 0,
                "selection_event_arms": 2,
                "retention_flips": 0,
            },
        },
    )
    assert "1/2 omitted" in report.integration_audit(tmp_path, "source")
    with pytest.raises(ValueError, match="different result"):
        report.integration_audit(tmp_path, "other")


def test_glucose_diagnostic_identifies_future_glucose_and_validates_source(tmp_path):
    assert report.conditional_glucose(tmp_path, "source") == ""
    values = {"lag_min": 30.0, "peak_times_min": [89.0, 131.0]}
    features = dict.fromkeys(
        ("observed", "simulated_glucose", "observed_glucose"), values
    )
    arm = {
        f"secretion_{mode}": {"features": features} for mode in ("control", "routed")
    }
    sealed_write(
        tmp_path / "conditional.json",
        {
            "summary": "source",
            "parameters_refitted": False,
            "selection_changed": False,
            "uses_target_at_future_times": True,
            "events": {"assessment": {key: {"arms": arm} for key in report.EXAMPLES}},
        },
    )
    section = report.conditional_glucose(tmp_path, "source")
    assert "future glucose" in section and "89, 131" in section
    with pytest.raises(ValueError, match="fixed-coefficient"):
        report.conditional_glucose(tmp_path, "mismatch")
