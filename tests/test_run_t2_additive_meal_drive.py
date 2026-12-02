"""Independent selection, conditioning and immutable omitted assessment."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_additive_meal_drive as runner


def group(*, small_pass=2, fasting=1, failures=(), utilization_nmse=1.0):
    return {
        "all": {
            "paired_peaks": {"applicable": 2, "all_within_10": 2},
            "meal_events": 2,
            "complete_with_peaks": ["a", "b"],
            "target_nmse": {"Gp": 1.0, "I": 1.0, "U": utilization_nmse},
            "first_meal": {"matched": small_pass, "applicable": 2},
            "fasting": {"event_count": fasting, "last_hour_rmse_failures": failures},
        }
    }


def test_retention_requires_every_applicable_selection_gate():
    assert runner.eligibility(group(), group())["all_criteria"]
    for candidate in (
        group(small_pass=1),
        group(failures=["c"]),
        group(utilization_nmse=1.11),
    ):
        gate = runner.eligibility(candidate, group())
        assert not gate["all_criteria"]
        assert not gate["assessed_gates_pass"]
    absent = runner.eligibility(group(fasting=0), group())
    assert absent["fasting_guard"] == "unassessed"
    assert absent["assessed_gates_pass"] and not absent["all_criteria"]


def test_forecast_does_not_receive_post_initial_target_values(monkeypatch):
    row = {
        "time": [0, 1],
        "trajectory_id": "train_000",
        "inputs": {},
        "auxiliaries": {},
        "targets": {"Gp": [7, 8], "I": [2, 4], "U": [1, 2]},
    }
    monkeypatch.setattr(runner.fit_engine, "predict", lambda _, r: r["targets"])
    assert runner._predict("absorption_additive", {}, row) == {"Gp": [7], "I": [2]}


def test_run_locks_all_decisions_before_any_omitted_scoring(tmp_path, monkeypatch):
    rows = {f"train_{i:03d}": {} for i in range(16)}
    panels = runner.primary.prior.panels(set(rows))
    monkeypatch.setattr(runner.primary.prior.base, "load_rows", lambda: rows)
    monkeypatch.setattr(
        runner, "plan_for", lambda *args: {"panels": panels, "protocol": "test"}
    )
    calls = []

    def fit(fold, **kwargs):
        calls.append(fold)
        return {}, sealed_write(tmp_path / "decisions" / f"{fold}.json", {"fold": fold})

    def assess(root, results, choices, rows):
        assert set(results) == set(choices["decisions"]) == set(panels)
        assert sealed_read(root / "choices.json") == choices
        assert calls[-len(panels) :] == list(panels)
        calls.append("assess")
        return {}

    monkeypatch.setattr(runner, "fit_panel", fit)
    monkeypatch.setattr(runner, "assess", assess)
    first = runner.run(tmp_path, workers=1)
    assert calls == [*panels, "assess"]
    assert first == runner.run(tmp_path, workers=1)
    assert not first["official_validation_accessed"] and not first["test_accessed"]


def test_rejects_changed_decision_after_omitted_lock(tmp_path):
    lock = sealed_write(tmp_path / "choices.json", {"decisions": {"fold0": "abc"}})
    with pytest.raises(ValueError, match="all registered decisions"):
        runner.assess(tmp_path, {"fold0": ({}, {"artifact_sha256": "other"})}, lock, {})


def test_reference_cohort_and_code_are_authenticated(tmp_path, monkeypatch):
    rows = {f"train_{i:03d}": {} for i in range(16)}
    panels = runner.primary.prior.panels(set(rows))
    plan = sealed_write(
        tmp_path / "plan.json",
        {
            "training_sha256": runner.content_sha256(rows),
            "panels": panels,
            "code": {"runner": "fixed"},
            "selection": "prior",
        },
    )
    sealed_write(
        tmp_path / "choices.json",
        {"plan": plan["artifact_sha256"], "decisions": dict.fromkeys(panels, "id")},
    )
    monkeypatch.setattr(runner.primary, "_code_identity", lambda: {"runner": "fixed"})
    p = runner.plan_for(tmp_path, rows, budget=37)
    assert p["panels"] == panels and p["fit_budget_per_endpoint"] == 37
    rows["train_001"]["time"] = [0]
    with pytest.raises(ValueError, match="Archived primary"):
        runner.plan_for(tmp_path, rows, budget=37)
