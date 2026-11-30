"""Exercise paired forecast isolation, coverage and fasting denominators."""

from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import validate_t2_basal_equilibrium as study


def test_fasting_means_include_delayed_first_meal_and_exclude_time_zero():
    t = np.arange(5.0)
    y = np.ones(5)
    p = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    zero = np.zeros(5)
    rate = (t == 3).astype(float)
    row = study.fasting(t, rate, zero, y, p)
    assert (row["fasting_samples"], row["fasting_mae"], row["premeal_onset_error"]) == (
        2,
        1.5,
        2,
    )
    assert row["delayed_meal"] and row["control_rmse"] is None
    at_start = study.fasting(t, (t == 1), zero, y, p)
    assert at_start["fasting_samples"] == 0
    assert at_start["fasting_mae"] is None and at_start["premeal_onset_error"] is None
    control = study.fasting(t, zero, zero, y, p)
    assert control["control_rmse"] == pytest.approx(np.sqrt(7.5))
    assert control["final_insulin_predicted"] == 5
    assert study.fasting(t, rate, t == 1, y, p)["premeal_onset_error"] is None


def test_both_arm_locks_before_scores_and_pair_on_common_events(tmp_path):
    keys = study.EVENTS
    plan = sealed_write(
        tmp_path / "plan.json",
        {"models": {"parent": "p", "basal": "b"}, "events": keys},
    )
    t = np.arange(80.0)
    endpoints = {
        a: {"name": a, "scales": dict.fromkeys(study.meal_metrics.TARGETS, 1.0)}
        for a in study.ARMS
    }

    class InitialOnly:
        def __getitem__(self, index):
            assert index == 0
            return 1.0

    rows = {
        key: {
            "trajectory_id": key,
            "time": t,
            "targets": {"Gp": InitialOnly(), "I": InitialOnly()},
            "inputs": {
                study.prior.fits.MEAL: (t == 4).astype(float) * i,
                study.prior.fits.INFUSION: 0 * t,
            },
            "auxiliaries": {},
        }
        for i, key in enumerate(keys)
    }

    def predictor(model, row):
        assert row["targets"] == {"Gp": [1.0], "I": [1.0]}
        if model["name"] == "parent" and row["trajectory_id"] == keys[-1]:
            raise ValueError("failed parent event")
        return dict.fromkeys(study.meal_metrics.TARGETS, np.ones(len(t)))

    with pytest.raises(FileNotFoundError):
        study.score_pair(tmp_path, plan, endpoints, rows)
    lock = study.forecast_pair(tmp_path, plan, endpoints, rows, predictor)
    assert lock == study.forecast_pair(tmp_path, plan, endpoints, rows, predictor)
    for row in rows.values():
        row["targets"] = dict.fromkeys(study.meal_metrics.TARGETS, 2 + 0 * t)
    summary = study.score_pair(tmp_path, plan, endpoints, rows)
    assert summary == study.score_pair(tmp_path, plan, endpoints, rows)
    assert summary["common_events"] == keys[:-1]
    assert summary["arms"]["basal"]["qualified"] == 4
    assert summary["arms"]["parent"]["metrics"]["premeal_events"] == 2
    assert summary["paired"]["control_rmse"]["percent_reduction"] == 0.0
    (tmp_path / "basal/forecast-lock.json").unlink()
    with pytest.raises(FileNotFoundError):
        study.score_pair(tmp_path, plan, endpoints, rows)


def test_frozen_manifest_required_before_validation_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(
        study.prior, "load_validation", lambda: pytest.fail("premature data read")
    )
    assert study.design(tmp_path / "official-validation")["events"] == study.EVENTS
    with pytest.raises(FileNotFoundError):
        study.prepare(tmp_path, SimpleNamespace(__file__=__file__))
    for a in study.ARMS:
        sealed_write(tmp_path / f"deployment/{a}/model.json", {"endpoint": {}})
    sealed_write(
        tmp_path / "deployment/manifest.json", {"models": {"parent": "p", "basal": "b"}}
    )
    with pytest.raises(ValueError, match="model pair"):
        study.prepare(tmp_path, SimpleNamespace(__file__=__file__))
