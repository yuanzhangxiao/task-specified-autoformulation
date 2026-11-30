"""Fasting windows, equal fit budgets and frozen T2 training-only selection."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_t2_basal_equilibrium as trial


def test_fasting_window_excludes_time_zero_and_ends_before_infusion_rise():
    t = [0, 1, 2, 3, 4]
    y = [30, 20, 10, 100, 120]
    p = [90, 18, 6, 200, 200]
    r = trial.fasting_metrics(t, [0] * 5, [0, 0, 0, 1, 0], y, p)
    assert r["fasting_samples"] == 2
    assert r["fasting_mae"] == 3
    assert not r["no_intervention"]
    early = trial.fasting_metrics(t, [0, 1, 2, 1, 0], [0] * 5, y, p)
    assert early["fasting_samples"] == 0 and early["fasting_mae"] is None
    untreated = trial.fasting_metrics(t, [0] * 5, [0] * 5, y, p)
    assert untreated["no_intervention"] and untreated["fasting_samples"] == 4
    with pytest.raises(ValueError, match="nonnegative"):
        trial.fasting_metrics(t, [0] * 5, [0, 0, 0, -1, 0], y, p)


def test_matched_reproducible_fit_selection_export_and_assessment(tmp_path):
    t = np.arange(81.0)
    rows = {}
    for i in range(16):
        key = f"train_{i:03d}"
        meal = (
            (t == 4).astype(float) if i not in (0, 11, 12, 13, 14) else np.zeros(len(t))
        )
        series = t * 0.1 + 1 + i
        rows[key] = {
            "time": t,
            "trajectory_id": key,
            "auxiliaries": {},
            "targets": dict.fromkeys(trial.meal.TARGETS, series),
            "inputs": {
                trial.original.MEAL: meal,
                trial.original.INFUSION: np.zeros(len(t)),
            },
        }
    calls = []

    def fit(fit_rows, family, start, budget):
        calls.append(
            (family, start, budget, tuple(r["trajectory_id"] for r in fit_rows))
        )
        return {"nfev": budget, "qualified": True, "family": family, "start": start}

    def predict(ep, row):
        assert set(row["targets"]) == {"Gp", "I"}
        assert all(len(v) == 1 for v in row["targets"].values())
        y = np.full_like(row["time"], row["targets"]["I"][0] + ep["start"])
        return dict.fromkeys(trial.meal.TARGETS, y)

    engine = SimpleNamespace(
        __file__=__file__, fit=fit, predict=predict, equations=lambda f: {"family": f}
    )
    config = json.loads(trial.CONFIG.read_text())
    with pytest.raises(FileNotFoundError):
        trial.assess(tmp_path, config, rows, engine)
    selection = trial.select(tmp_path, config, rows, engine)
    assert len(calls) == 12
    for ep in selection["episodes"]:
        assert not set(ep["fit_ids"]) & set(ep["assessment_ids"] + ep["selection_ids"])
    exported = trial.export(tmp_path, config, rows, engine)
    assert not (tmp_path / "summary.json").exists()
    assert set(exported["models"]) == {"parent", "basal"}
    assert len(calls) == 18
    assessed = trial.assess(tmp_path, config, rows, engine)
    for arm in assessed["arms"].values():
        assert arm["assessment_qualified"] == 16
        assert arm["fit_requests"] == 6
        assert arm["nfev"] == 7200
        assert arm["metrics"]["no_intervention_events"] == 5
    assert trial.select(tmp_path, config, rows, engine) == selection
    assert trial.export(tmp_path, config, rows, engine) == exported
    assert trial.assess(tmp_path, config, rows, engine) == assessed
    assert len(calls) == 18


def test_normalization_requires_training_support():
    t = np.arange(65)
    row = {
        "targets": dict.fromkeys(trial.meal.TARGETS, t + 10),
        "inputs": {
            trial.original.MEAL: np.ones(65),
            trial.original.INFUSION: np.zeros(65),
        },
    }
    with pytest.raises(ValueError, match="fasting samples"):
        trial._scales([row])
