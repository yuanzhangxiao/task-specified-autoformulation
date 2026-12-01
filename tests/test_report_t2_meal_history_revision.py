"""Checks for the training-event meal audit and source-verified report."""

from pathlib import Path

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import report_t2_meal_history_revision as report
from scripts import t2_meal_shape_audit as shape

VAR = dict.fromkeys(shape.TARGETS, 100.0)


def trajectory(insulin):
    return {
        "I": np.asarray(insulin, dtype=float).tolist(),
        "Gp": [90.0] * len(insulin),
        "U": [1.0] * len(insulin),
    }


def test_split_meal_checks_both_peak_times_and_applies_only_to_split_meals():
    t = np.arange(121)
    first = 80 * np.exp(-((t - 28) ** 2) / 30)
    second = 40 * np.exp(-((t - 72) ** 2) / 30)
    meal = np.zeros(len(t))
    meal[[2, 53]] = 1
    observed = trajectory(20 + first + second)
    one_peak = shape.shape_event(t, meal, observed, trajectory(20 + first), VAR)
    assert one_peak["checks"]["timing"] and one_peak["checks"]["rise"]
    assert not one_peak["checks"]["split_peaks"]
    assert one_peak["prominent_peaks"] == {"observed": [28, 72], "forecast": [28]}
    shifted = shape.shape_event(
        t, meal, observed, trajectory(20 + first + np.roll(second, 11)), VAR
    )
    assert not shifted["checks"]["split_peaks"]
    perfect = shape.shape_event(t, meal, observed, observed, VAR)
    control = shape.shape_event(t, meal * 0, observed, observed, VAR)
    summary = shape.shape_summary({"split": perfect, "control": control})
    assert summary["all_meal_checks_matched"] == ["split"]
    assert summary["checks"]["split_peaks"] == {
        "matched": 1,
        "applicable": 1,
        "failed_ids": [],
    }
    assert control["checks"] == {}


def toy_receipt(event, role):
    t = np.arange(121)
    meal, infusion = np.zeros(len(t)), np.zeros(len(t))
    if event in {"train_003", "train_015"}:
        meal[4] = 1
    if event == "train_015":
        infusion[70:75] = 10
    insulin = 40.0 + np.cumsum(infusion)
    observed = trajectory(insulin)
    return {
        "event": event,
        "role": role,
        "fold": "f0",
        "variances": VAR,
        "time": t.tolist(),
        "inputs": {report.MEAL: meal.tolist(), report.INFUSION: infusion.tolist()},
        "observed": observed,
        "predictions": {
            "parent": trajectory(np.full_like(t, 40)),
            "selected": observed,
        },
    }


def test_paired_infusion_uses_shared_fit_and_compares_same_time():
    control = toy_receipt("train_003", "full")
    infused = toy_receipt("train_015", "full")
    contrast = shape.infusion_contrast(control, infused, report.MEAL, report.INFUSION)
    assert contrast["infusion_onset_min"] == 69
    assert contrast["time_at_max_increase_min"] == 74
    assert contrast["observed_max_increase"] == 50
    assert contrast["selected"]["at_measured_max"] == 50
    assert contrast["selected"]["rmse_after_onset"] == 0
    assert contrast["parent"]["rmse_after_onset"] > 0
    with pytest.raises(ValueError, match="matched initial targets, meal and fold"):
        shape.infusion_contrast(
            control, infused | {"fold": "f1"}, report.MEAL, report.INFUSION
        )


def test_registered_report_preserves_training_scope(tmp_path, monkeypatch):
    summaries, digests = {}, {}
    for role in report.ROLES:
        curves = {i: toy_receipt(i, role) for i in report.IDS}
        digests[role] = {
            k: sealed_write(tmp_path / "curves" / role / f"{k}.json", value)[
                "artifact_sha256"
            ]
            for k, value in curves.items()
        }
        audit = report.audit_role(curves)
        summaries[role] = {k: {"metrics": v} for k, v in audit["summary"].items()}
    summary = sealed_write(
        tmp_path / "summary.json",
        {
            "curves": digests,
            "folds": {"full": {"selected": "parent", "shape_only": "parent"}},
            **summaries,
        },
    )
    monkeypatch.setattr(report, "_plot", lambda *args: None)
    path = report.report(tmp_path)
    assert path.is_file() and "Held-out training schedules" in path.read_text()
    audit = sealed_read(tmp_path / "shape-audit.json")
    assert audit["summary_digest"] == summary["artifact_sha256"]
    assert len(audit["roles"]["assessment"]["events"]["selected"]) == 16
    with pytest.raises(ValueError, match="Unknown training assessment"):
        report.load_curves(tmp_path, summary, "validation")
    del summary["curves"]["assessment"]["train_000"]
    with pytest.raises(ValueError, match="complete registered training cohort"):
        report.load_curves(tmp_path, summary, "assessment")
    summary["curves"]["assessment"]["train_000"] = "wrong"
    with pytest.raises(ValueError, match="differs from the registered"):
        report.load_curves(Path(tmp_path), summary, "assessment")
