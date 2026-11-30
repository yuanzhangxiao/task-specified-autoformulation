"""Protect undershoot measurement, blind forecasting and matched coverage."""

from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import validate_t2_insulin_undershoot as study


def test_undershoot_uses_observed_initial_and_separates_depth_from_timing():
    t = [0, 10, 15, 30]
    result = study.undershoot(t, [8, 7, 6, 6], [8, 5, 8, 7], 10)
    assert result["reference"] == 8
    assert result["observed_nadir_time_min"] == 15
    assert result["predicted_nadir_time_min"] == 10
    assert result["observed_depth"] == 2 and result["predicted_depth"] == 3
    assert result["error_at_observed_nadir"] == 2
    assert result["captured"] and not result["false_positive"]
    at_threshold = study.undershoot(t, [12, 9, 10, 11], [12, 8, 9, 10], 10)
    assert at_threshold["observed_depth"] == 1 and at_threshold["false_positive"]
    outside = study.undershoot(t, [5, 9, 10, 11], [5, 8, 9, 10], 10)
    assert outside["observed_depth"] == 0 and outside["observed_nadir_time_min"] == 10
    with pytest.raises(ValueError, match="aligned"):
        study.undershoot([0, 3], [4, 5], [4], 4)


def test_both_frozen_forecasts_required_and_failures_counted(tmp_path):
    from scripts import t2_meal_revision_fits as fits

    t = np.arange(0, 80, dtype=float)
    events = ["val_000", "val_001"]
    models = {
        a: {"name": a, "basal_level": 10, "scales": dict.fromkeys(fits.TARGETS, 1.0)}
        for a in study.FAMILIES
    }
    plan = sealed_write(
        tmp_path / "plan.json",
        {"events": events, "models": {"parent": "p", "revised": "r"}},
    )

    class InitialOnly:
        def __getitem__(self, i):
            assert i == 0
            return 10.0

    rows = {
        event: {
            "time": t,
            "targets": {"I": InitialOnly(), "Gp": InitialOnly()},
            "auxiliaries": {},
            "inputs": {fits.MEAL: (t == 2).astype(float) * i, fits.INFUSION: t * 0},
        }
        for i, event in enumerate(events)
    }

    def predict(model, row):
        assert row["targets"] == {"I": [10.0], "Gp": [10.0]}
        if model["name"] == "parent" and row["trajectory_id"] == events[-1]:
            raise ValueError("synthetic model failure")
        y = np.full(t.shape, 10.0)
        if model["name"] == "revised":
            y[2] = 7.0
        return dict.fromkeys(fits.TARGETS, y)

    with pytest.raises(FileNotFoundError):
        study.score_pair(tmp_path, plan, models, rows)
    lock = study.forecast_pair(tmp_path, plan, models, rows, predict)
    assert study.forecast_pair(tmp_path, plan, models, rows, predict) == lock
    y = np.full(t.shape, 10.0)
    y[2] = 7.0
    for row in rows.values():
        row["targets"] = dict.fromkeys(fits.TARGETS, y)
    result = study.score_pair(tmp_path, plan, models, rows)
    assert result == study.score_pair(tmp_path, plan, models, rows)
    assert result["common_events"] == events[:1]
    assert result["paired"]["observed_nadir_mae"] == {
        "parent": 3.0,
        "revised": 0.0,
        "revised_minus_parent": -3.0,
    }
    assert result["arms"]["revised"]["metrics"]["undershoots_captured"] == 2
    assert result["paired_metrics"]["revised"]["undershoots_captured"] == 1
    assert result["arms"]["parent"]["failures"] == {
        events[-1]: "synthetic model failure"
    }
    (tmp_path / "revised" / "forecast-lock.json").unlink()
    with pytest.raises(FileNotFoundError):
        study.score_pair(tmp_path, plan, models, rows)
    assert not result["benchmark_test_accessed"]


def test_requires_actual_frozen_training_choices(tmp_path, monkeypatch):
    monkeypatch.setattr(
        study.original, "load_validation", lambda: pytest.fail("opened validation")
    )
    design = study.design(tmp_path / "official-validation")
    assert design["families"] == study.FAMILIES
    assert design["threshold_pmol_per_L"] == 1.0
    plan = sealed_write(tmp_path / "plan.json", {"config": {"arms": study.FAMILIES}})
    sealed_write(tmp_path / "choices.json", {"plan_sha256": plan["artifact_sha256"]})
    sealed_write(
        tmp_path / "deployment/manifest.json",
        {"plan_sha256": plan["artifact_sha256"], "choices_sha256": "different"},
    )
    with pytest.raises(ValueError, match="locked choices"):
        study.prepare(tmp_path, SimpleNamespace(__file__=__file__))
