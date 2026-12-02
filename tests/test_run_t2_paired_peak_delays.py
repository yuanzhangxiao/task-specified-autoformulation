"""Training partitions, independent hypothesis decisions and forecast inputs."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_paired_peak_delays as trial


def group(n_pairs=2, joint=2, complete=2, u_error=1.0):
    return {
        "all": {
            "paired_peaks": {"applicable": n_pairs, "all_within_10": joint},
            "meal_events": 2,
            "complete_with_peaks": list(range(complete)),
            "target_nmse": {"Gp": 1.0, "I": 1.0, "U": u_error},
        }
    }


def test_keep_multiple_eligible_models_and_report_failing_checks():
    parent = group()
    for arm in trial.HYPOTHESES:
        assert trial.eligibility(group(), parent)["all_criteria"], arm
    bad = trial.eligibility(group(u_error=1.11), parent)
    assert bad["timing_only"] and bad["insulin_checklist"]
    assert not bad["all_criteria"] and bad["guard_failures"] == ["U"]
    assert not trial.eligibility(group(complete=1), parent)["all_criteria"]
    assert not trial.eligibility(group(n_pairs=0, joint=0), parent)["timing_only"]
    assert not trial.eligibility(group(joint=1), parent)["timing_and_guard"]


def test_forecast_receives_only_permitted_target_initials(monkeypatch):
    row = {
        "trajectory_id": "train_004",
        "time": [0, 1],
        "inputs": {},
        "auxiliaries": {},
        "targets": {"Gp": [91, 94], "I": [22, 33], "U": [1, 2]},
    }
    monkeypatch.setattr(trial.fits, "predict", lambda _, x: x["targets"])
    assert trial.predict("secretion", {}, row) == {"Gp": [91], "I": [22]}


def test_source_parent_identity_and_fit_cohort(tmp_path):
    split = {"fit_ids": ["a"], "selection_ids": ["b"], "assessment_ids": ["c"]}
    reference = {"parent": {"fit_ids": ["a"]}, "choice": {"target": "I"}}
    parent = sealed_write(tmp_path / "parents/fold.json", {"value": reference})
    decision = sealed_write(
        tmp_path / "decisions/fold.json",
        split
        | {
            "plan": "old",
            "endpoints": {"parent": parent["artifact_sha256"]},
        },
    )
    plan = {
        "original_plan": "old",
        "original_choices": {
            "decisions": {"fold": decision["artifact_sha256"]},
        },
    }
    assert trial.parent_model(tmp_path, "fold", split, plan) == reference | {
        "choice": None,
        "calibration": None,
    }
    with pytest.raises(ValueError, match="Wrong source"):
        trial.parent_model(tmp_path, "fold", split | {"fit_ids": ["c"]}, plan)


def test_all_fold_decisions_precede_omitted_scoring(tmp_path, monkeypatch):
    rows = {f"train_{j:03d}": {} for j in range(16)}
    panels = trial.prior.panels(set(rows))
    monkeypatch.setattr(trial.prior.base, "load_rows", lambda: rows)
    monkeypatch.setattr(
        trial,
        "plan_for",
        lambda *args: {
            "protocol": "test",
            "panels": panels,
        },
    )
    calls = []

    def fit(key, **kwargs):
        calls.append(key)
        d = {"fold": key, "endpoints": {}, "eligibility": {}}
        return {}, sealed_write(tmp_path / "decisions" / f"{key}.json", d)

    def assess(root, role, results, choices, rows):
        if role == "omitted":
            assert calls == list(panels)
            assert set(sealed_read(root / "choices.json")["decisions"]) == set(panels)
        calls.append(role)
        return {}

    monkeypatch.setattr(trial, "fit_panel", fit)
    monkeypatch.setattr(trial, "assess", assess)
    summary = trial.run(tmp_path, workers=1)
    assert calls == [*panels, "omitted", "full", "full"]
    assert not summary["test_accessed"] and not summary["official_validation_accessed"]
