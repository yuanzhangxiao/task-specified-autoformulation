"""Separation and resume checks for a complete two-task validation rehearsal."""

from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_bounded_rehearsal as run


class TinyTask:
    def __init__(self, root: Path, *, fail: bool = False):
        self.root, self.fail = root, fail
        self.fit_count = self.forecasts = self.scores = self.data_reads = 0

    def plan(self):
        return {"fit": ["train_1", "train_2"], "budget": 3}

    def train(self, root, plan):
        self.fit_count += 1
        events = {k: {"nmse": 0.1, "features": {"peak": True}} for k in plan["fit"]}
        return {
            "control": "linear",
            "target": "x",
            "models": {"linear": {"gain": 2}},
            "candidates": {
                "linear": {
                    "valid": True,
                    "hypothesis": "linear response",
                    "complexity": 1,
                    "events": events,
                }
            },
            "equations": {"linear": "x' = 2u"},
        }

    def validation_inputs(self):
        assert set(sealed_read(self.root / "choices.json")["decisions"]) == {"a", "b"}
        return {"val_1": {"x0": 4.0, "time": [0, 1, 2]}}

    def forecast(self, model, inputs):
        self.forecasts += 1
        if self.fail:
            raise ArithmeticError("Divergence")
        return {"x": [inputs["x0"] + model["gain"] * t for t in inputs["time"]]}

    def validation_observations(self):
        assert set(sealed_read(self.root / "forecasts.json")["receipts"]) == {"a", "b"}
        self.data_reads += 1
        return {"val_1": {"time": [0, 1, 2], "targets": {"x": [4, 6, 8]}}}

    def score(self, model, measured, curves):
        self.scores += 1
        assert measured["targets"] == curves
        return {"nmse": 0.0, "target_nmse": {"x": 0.0}, "features": {"peak": True}}


def test_global_lock_before_data_and_deterministic_resume(tmp_path):
    tasks = {"a": TinyTask(tmp_path), "b": TinyTask(tmp_path, fail=True)}
    plan = run.prepare(tmp_path, tasks, {"code": 1})
    with pytest.raises(FileNotFoundError):
        run.forecast_all(tmp_path, tasks, plan)
    run.freeze(tmp_path, tasks, plan)
    with pytest.raises(FileNotFoundError):
        run.assess(tmp_path, tasks, plan)
    assert sum(t.data_reads + t.forecasts for t in tasks.values()) == 0
    run.forecast_all(tmp_path, tasks, plan)
    first = run.assess(tmp_path, tasks, plan)
    assert first["tasks"]["a"]["scores"]["linear"]["mean_event_nmse"] == 0
    bad = first["tasks"]["b"]["scores"]["linear"]
    assert (
        bad["mean_event_nmse"] is None and bad["expected"] == 1 and bad["scored"] == 0
    )
    assert bad["events"]["val_1"]["status"] == "forecast_failed"
    run.freeze(tmp_path, tasks, plan)
    run.forecast_all(tmp_path, tasks, plan)
    assert run.assess(tmp_path, tasks, plan) == first
    assert all(t.fit_count == t.forecasts == 1 for t in tasks.values())
    with pytest.raises(ValueError, match="frozen artifact differs"):
        run.prepare(tmp_path, tasks, {"code": 2})


def test_damaged_second_task_blocks_both_outcome_reads(tmp_path):
    tasks = {k: TinyTask(tmp_path) for k in ("a", "b")}
    plan = run.prepare(tmp_path, tasks, {})
    run.freeze(tmp_path, tasks, plan)
    run.forecast_all(tmp_path, tasks, plan)
    (tmp_path / "b/forecasts/val_1/linear.json").write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        run.assess(tmp_path, tasks, plan)
    assert all(t.data_reads == 0 for t in tasks.values())
