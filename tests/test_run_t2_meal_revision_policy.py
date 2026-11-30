"""Check equal fit counts, training-only nomination and disjoint assessments."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_t2_meal_revision_policy as experiment


def test_separate_meal_diagnostics_and_next_revision():
    config = json.loads(experiment.CONFIG.read_text())
    rows = {
        "x": {
            "meal_count": 1,
            "peak_time_error_min": -90,
            "rise_error": 0.2,
            "late_change_error": 2,
        }
    }
    first, diag = experiment.nominate(rows, {"parent"}, 10, config)
    assert first == "delay" and diag["reason"] == "timing"
    assert experiment.nominate(rows, {"delay"}, 10, config)[0] == "delay2"
    rows["x"]["peak_time_error_min"] = 92
    assert experiment.nominate(rows, set(), 10, config)[0] == "recovery"
    rows["x"]["rise_error"] = -4
    assert experiment.nominate(rows, set(), 10, config)[0] == "saturation"
    with pytest.raises(ValueError, match="No fitting meal"):
        experiment.nominate({}, set(), 10, config)


def test_groups_cannot_repeat_held_out_event():
    config = json.loads(experiment.CONFIG.read_text())
    config["groups"]["D"][0] = 1
    with pytest.raises(ValueError, match="partition"):
        experiment._groups(config)


def test_equal_budget_resumes_and_hides_future_targets(tmp_path):
    config = json.loads(experiment.CONFIG.read_text())
    t = np.arange(65.0)
    rows = {}
    for i in range(16):
        key = f"train_{i:03d}"
        rows[key] = {
            "trajectory_id": key,
            "time": t,
            "targets": dict.fromkeys(experiment.metrics.TARGETS, t + (i + 1)),
            "inputs": {"meal_rate_g_per_min": (t == 2).astype(float)},
        }

    calls = []

    def fit(training, family, start, budget):
        calls.append(
            (tuple(r["trajectory_id"] for r in training), family, start, budget)
        )
        return {"qualified": True, "family": family, "start": start, "nfev": budget}

    def predict(ep, allowed):
        assert all(len(series) == 1 for series in allowed["targets"].values())
        return {
            name: np.ones(len(allowed["time"])) * series[0]
            for name, series in allowed["targets"].items()
        }

    engine = SimpleNamespace(fit=fit, predict=predict, __file__=__file__)
    with pytest.raises(FileNotFoundError):
        experiment.assess(tmp_path, config, rows, engine)
    choices = experiment.select(tmp_path, config, rows, engine)
    expected = experiment.assess(tmp_path, config, rows, engine)
    assert len(calls) == expected["physical_distinct_fits"]
    assert len({c[0] for c in calls}) == 2
    assert {c[-1] for c in calls} == {1200}
    for episode in choices["episodes"]:
        assert not (set(episode["selection_ids"]) & set(episode["assessment_ids"]))
        assert not (
            set(episode["fit_ids"])
            & (set(episode["selection_ids"]) | set(episode["assessment_ids"]))
        )
        for arm in episode["arms"].values():
            assert len(arm["candidates"]) == 3
    for arm in expected["arms"].values():
        assert arm["assessment_attempted"] == arm["assessment_qualified"] == 16
        assert arm["fit_requests"] == 6
        assert arm["nfev"] == 7200
    calls.clear()
    assert choices == experiment.select(tmp_path, config, rows, engine)
    assert calls == []
    assert expected == experiment.assess(tmp_path, config, rows, engine)
    (tmp_path / "fits" / "AB" / "parent-start0.json").write_text("{}")
    with pytest.raises(ValueError, match="artifact digest differs"):
        experiment.assess(tmp_path, config, rows, engine)
