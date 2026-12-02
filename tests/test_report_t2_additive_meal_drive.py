"""Make sure report figures and the training-only provenance check work."""

import numpy as np
import pytest

from scripts import report_t2_additive_meal_drive as report
from scripts import t2_first_meal_scores as scores


def test_plot_is_rendered_from_both_models_on_three_schedules(tmp_path):
    t = np.arange(181)
    inputs = {scores.MEAL: np.where(t == 20, 3.0, 0), scores.INFUSION: t * 0}
    y = dict.fromkeys(("Gp", "I", "U"), t + 10)
    row = {"time": t, "inputs": inputs, "targets": y}
    s = scores.measure(row, y, dict.fromkeys(y, 1))
    curve = {
        "time": t,
        "inputs": inputs,
        "observed": y,
        "metrics": dict.fromkeys(report.MODELS, s),
        "predictions": dict.fromkeys(report.MODELS, y),
    }
    curves = dict.fromkeys(report.EXAMPLES, curve)
    path = tmp_path / "insulin.png"
    report.plot_profiles(path, curves, "I")
    assert path.read_bytes().startswith(b"\x89PNG")


def test_report_fails_closed_for_heldout_or_mismatched_cohort(tmp_path):
    omitted = {
        arm: {"all": {"event_nmse": {"train_000": 0.1}}} for arm in report.MODELS
    }
    result = {
        "official_validation_accessed": True,
        "test_accessed": False,
        "omitted": omitted,
    }
    with pytest.raises(ValueError, match="training-only"):
        report._curves(tmp_path, result)
    result["official_validation_accessed"] = False
    omitted["absorption_additive"] = {"all": {"event_nmse": {}}}
    with pytest.raises(ValueError, match="rosters"):
        report._curves(tmp_path, result)
