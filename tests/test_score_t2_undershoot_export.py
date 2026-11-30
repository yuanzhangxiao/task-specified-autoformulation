"""Check reused control forecasts, blinded fixed-gain prediction and paired scoring."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import score_t2_undershoot_export as replay


def test_design_can_be_locked_before_reading_validation_or_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(
        replay.study.original,
        "load_validation",
        lambda: pytest.fail("validation opened"),
    )
    spec = replay.design(tmp_path)
    assert spec == replay.design(tmp_path)
    assert not spec["primary_registered_comparison"] and not spec["fresh_confirmation"]
    assert not spec["validation_selection"] and not spec["benchmark_test_accessed"]
    assert spec["events"] == [f"val_{i:03}" for i in range(4)]


def test_parent_is_replayed_unchanged_and_new_forecast_precedes_scoring(tmp_path):
    t = np.arange(80, dtype=float)
    zero, ten = (t * 0).tolist(), (t * 0 + 10).tolist()
    y = ten.copy()
    y[6] = 7
    name = "val_000"
    archive = sealed_write(
        tmp_path / "old.json",
        {
            "id": name,
            "time": t.tolist(),
            "meal_rate": zero,
            "infusion_rate": zero,
            "error": None,
            "predicted": dict.fromkeys(replay.engine.TARGETS, ten),
        },
    )
    plan = sealed_write(
        tmp_path / "comparison/plan.json",
        {
            "events": [name],
            "models": {"parent": "old", "revised": "frozen"},
            "design_sha256": "registered",
            "primary_parent_forecasts": {name: archive["artifact_sha256"]},
        },
    )
    eps = {
        arm: {"basal_level": 10, "scales": dict.fromkeys(replay.engine.TARGETS, 1)}
        for arm in ("parent", "revised")
    }
    row = {
        "time": t,
        "inputs": {replay.engine.MEAL: zero, replay.engine.INFUSION: zero},
        "auxiliaries": {},
        "targets": {"I": [10], "Gp": [10]},
    }

    def predict(endpoint, available):
        assert endpoint is eps["revised"] and available["targets"] == row["targets"]
        return dict.fromkeys(replay.engine.TARGETS, y)

    with pytest.raises(FileNotFoundError):
        replay.score(tmp_path, plan, eps, {name: row})
    with pytest.raises(ValueError, match="parent forecast or input schedule"):
        replay.forecast(
            tmp_path, plan, eps, {name: row | {"time": t + 1}}, {name: archive}, predict
        )
    replay.forecast(tmp_path, plan, eps, {name: row}, {name: archive}, predict)
    rows = {name: row | {"targets": dict.fromkeys(replay.engine.TARGETS, y)}}
    result = replay.score(tmp_path, plan, eps, rows)
    assert replay.score(tmp_path, plan, eps, rows) == result
    assert result["paired"]["observed_nadir_mae"]["parent"] == 3
    assert result["paired"]["observed_nadir_mae"]["revised"] == 0
    assert result["paired_metrics"]["revised"]["undershoots_captured"] == 1
    assert (
        not result["fresh_confirmation"] and not result["primary_registered_comparison"]
    )
