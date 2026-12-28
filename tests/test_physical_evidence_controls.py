import numpy as np
import pytest

from scripts.physical_evidence import controls, worlds


def test_generated_controls_are_independent_of_the_task_archive(monkeypatch):
    monkeypatch.setattr(controls, "DRAWS", 1024)
    monkeypatch.setattr(controls, "FIXED", 1024)
    a = controls.calibration(1)
    assert sum(k["n"] for k in a["bins"]) == 1024
    assert a["mean_lower"] <= a["mean_upper"]
    assert a["midpoint_brier"] < a["prior_midpoint_brier"]
    f = controls.fixed()
    assert f["all_miss"]["combined"] == 0
    assert f["rival_boundary"]["distance"][1] == pytest.approx(0.1)
    assert f["bias_allowed"]["combined"] == 0
    assert f["correlation_ignored"]["combined"] > f["correlation_known"]["combined"]


def test_uncertainty_in_the_effect_can_destroy_power():
    example = controls.relay()
    assert example["ordinary_ceiling"] == 0.5
    assert example["best_failing"]["power"] < 0.9
    assert example["allow_both_sides"][-1]["binary_pairs"] is None
    assert all(row["power"] > 0.9 for row in example["passing"])
    assert example["joint_at_binary_counts"] < 0.9


def test_indistinguishable_causal_label_cannot_be_accepted():
    levels = np.array([[0.5, 0.75], [0.5, 0.75], [0.375, 15 / 32]])
    experiment = worlds.Action(2, levels, np.eye(2) * 0.001)
    data = [(experiment, np.array([0.5, 0.75]))] * 100
    report = worlds.relative_assessment(data, np.full(3, 1 / 3), 0.95, 0.05, 0.01)
    assert report["relative"][0] == pytest.approx(0.5)
    assert report["outside_lower"] < 0.5
    assert not report["conditional_preference"]
    with pytest.raises(ValueError):
        worlds.relative_assessment(
            [(experiment, np.array([1.0, np.nan]))], np.full(3, 1 / 3), 0.95, 0.05, 0.01
        )
