"""Matched gain selection uses disjoint events, requires coverage and resolves ties."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import select_t2_undershoot_gain as diagnostic


def test_gain_eligibility_and_ties():
    trials = [
        {"complete": good, "gain": k, "metrics": {"nmse": a, "observed_nadir_mae": b}}
        for k, a, b, good in [
            (2, 0, 0, False),
            (1, 2, 1, True),
            (0.5, 2, 1, True),
            (0, 1, 2, True),
        ]
    ]
    assert diagnostic.gain_choice(trials, "nmse") == 0
    assert diagnostic.gain_choice(trials, "observed_nadir_mae") == 0.5
    assert diagnostic.gain_choice(trials, "gain_zero") == 0
    assert diagnostic.gain_choice(trials[:1], "nmse") is None
    with pytest.raises(ValueError, match="Unknown"):
        diagnostic.gain_choice(trials, "peak")


def test_gain_selection_lock_resume_and_future_target_scope(tmp_path, monkeypatch):
    trial, engine = diagnostic.trial, diagnostic.engine
    t = np.arange(81.0)
    rows = {}
    for i in range(16):
        key = f"train_{i:03d}"
        fasting = i in (0, 11, 12, 13, 14)
        y = 20 + np.sin(t / 10) * (1 + i % 3) if not fasting else 20 + t * 0
        rows[key] = {
            "trajectory_id": key,
            "time": t,
            "auxiliaries": {},
            "inputs": {
                engine.MEAL: (t == 4).astype(float) * (not fasting),
                engine.INFUSION: t * 0,
            },
            "targets": {"Gp": 100 + t * 0.01, "I": y, "U": t / 100 + 2},
        }
    cfg = diagnostic.json.loads(trial.CONFIG.read_text())
    dest = tmp_path / "fixed-gain"
    calls = []

    def fit(records, family, start, budget):
        basal, glucose = engine.fasting_references(records)
        return {
            "family": family,
            "qualified": True,
            "nfev": 1,
            "start": start,
            "parameters": {},
            "fit_ids": [r["trajectory_id"] for r in records],
            "basal_level": basal["basal_level"],
            "basal_calibration": basal,
            "fasting_glucose": glucose["fasting_glucose"],
        }

    def predict(ep, row):
        assert set(row["targets"]) == {"I", "Gp"} and len(row["targets"]["I"]) == 1
        calls.append((row["trajectory_id"], (dest / "choices.json").is_file()))
        gain = ep["parameters"].get("suppression_gain", 0)
        return {"I": 20 + gain * np.sin(t / 10), "Gp": 100 + t * 0.01, "U": 2 + t / 100}

    orchestrated = SimpleNamespace(__file__=engine.__file__, fit=fit, predict=predict)
    monkeypatch.setattr(engine, "load_rows", lambda: rows)
    monkeypatch.setattr(engine, "predict", predict)
    trial.select(tmp_path, cfg, rows, orchestrated)
    calls.clear()
    result = diagnostic.run(tmp_path, dest)
    assert result["common_events"] == sorted(rows)
    assert result["optimizer_calls"] == 0
    assert result["selection_event_forecasts"] == 96
    assert [locked for _, locked in calls[:96]] == [False] * 96
    assert all(locked for _, locked in calls[96:])
    assert len(calls) == 96 + result["distinct_assessment_event_forecasts"]
    assert diagnostic.run(tmp_path, dest) == result
    assert len(calls) == 96 + result["distinct_assessment_event_forecasts"]
