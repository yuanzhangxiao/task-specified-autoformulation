"""Train-only schedule splits, multi-target selection and curve integrity."""

import json

import numpy as np
import pytest

from scripts import run_t2_meal_history_revision as runner


def test_rotate_schedules_without_separating_shifted_replicates():
    ids = {f"train_{i:03d}" for i in range(16)}
    four = runner.panels(ids)
    assessed = []
    related = {"train_003", "train_006", "train_007", "train_015"}
    for p in four.values():
        fit, select, assess = (
            set(p[k]) for k in ("fit_ids", "selection_ids", "assessment_ids")
        )
        assert [len(x) for x in (fit, select, assess)] == [8, 4, 4]
        assert not (fit & select or fit & assess or select & assess)
        assert fit | select | assess == ids
        assert any(related <= role for role in (fit, select, assess))
        assessed.extend(assess)
    assert sorted(assessed) == sorted(ids)
    with pytest.raises(ValueError, match="Unexpected"):
        runner.panels(ids | {"validation_001"})


def test_shape_loss_cannot_override_disposal_guard():
    ref = {
        "nmse": 1.0,
        "target_nmse": {"Gp": 1.0, "I": 1.0, "U": 1.0},
        "meal_events": 2,
        "late_events": 2,
        "peak_time_mae_min": 30.0,
        "rise_mae": 30.0,
        "late_change_mae": 30.0,
    }
    unsafe = ref | {
        "nmse": 0.9,
        "target_nmse": {"Gp": 0.8, "I": 0.8, "U": 1.1},
        "peak_time_mae_min": 0.3,
        "rise_mae": 0.3,
        "late_change_mae": 0.3,
    }
    safe = ref | {"peak_time_mae_min": 20.0}
    choice = runner.choose(
        {"parent": ref, "linear_memory": safe, "history_joint": unsafe}, 10.0
    )
    assert choice["shape_only"] == choice["nmse_only"] == "history_joint"
    assert choice["guard_failures"]["history_joint"] == ["U"]
    assert choice["selected"] == "linear_memory"
    assert (
        runner.choose({"parent": ref, "history_joint": unsafe}, 10.0)["selected"]
        == "parent"
    )


def test_write_once_resume_and_corrupted_checkpoints(tmp_path):
    path = tmp_path / "result.json"
    first = runner.cached(path, {"a": 1}, lambda: {"answer": 2})

    def fail():
        pytest.fail("reran fit")

    assert first == runner.cached(path, {"a": 1}, fail)
    with pytest.raises(ValueError, match="dependencies"):
        runner.cached(path, {"a": 2}, fail)
    path.write_text(json.dumps(first | {"value": {"answer": 0}}))
    with pytest.raises(ValueError, match="digest"):
        runner.cached(path, {"a": 1}, fail)


def test_curve_receipt_contains_all_arms_and_forwards_selected(tmp_path, monkeypatch):
    k = "train_001"
    row = {
        "trajectory_id": k,
        "time": [0, 60, 90, 120],
        "targets": {"Gp": [100] * 4, "I": [10, 30, 40, 20], "U": [3] * 4},
        "inputs": {runner.base.MEAL: [0, 1, 0, 0], runner.base.INFUSION: [0] * 4},
    }
    models = {name: {"parent": {"basal_level": 10}} for name in runner.CANDIDATES}

    def simulate(name, model, row):
        return {k: np.array(v) + (name == "transit") for k, v in row["targets"].items()}

    monkeypatch.setattr(runner, "predict", simulate)
    choice = {
        "assessment_ids": [k],
        "selected": "transit",
        "artifact_sha256": "abc",
        "variances": dict.fromkeys(runner.base.TARGETS, 1.0),
    }
    curves, events = runner.assess_panel(
        tmp_path, "assessment", "fold0", {k: row}, models, choice
    )
    doc = runner.sealed_read(tmp_path / "curves" / "assessment" / f"{k}.json")
    assert curves[k] == doc["artifact_sha256"]
    assert doc["predictions"]["selected"] == doc["predictions"]["transit"]
    assert events["parent"][k]["nmse"] == 0
    assert events["selected"][k]["nmse"] == 1
    with pytest.raises(ValueError, match="changed"):
        runner.assess_panel(
            tmp_path,
            "assessment",
            "fold0",
            {k: row},
            models,
            choice | {"artifact_sha256": "other"},
        )
