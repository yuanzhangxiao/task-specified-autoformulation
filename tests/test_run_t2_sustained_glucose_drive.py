"""Exercise matching, sealed selection and first-window gates on the new comparison."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_sustained_glucose_drive as study
from tests.test_run_t2_additive_meal_drive import group


def test_phase_and_earlier_criteria_both_required():
    ref = group()
    candidate = group()
    p = candidate["all"]["first_profile"] = {"applicable": 2, "all_passed": 1}
    checks = study.eligibility(candidate, ref)
    assert checks["prior_criteria"] and not checks["all_criteria"]
    p["all_passed"] = 2
    assert study.eligibility(candidate, ref)["all_criteria"]
    candidate["all"]["fasting"]["event_count"] = 0
    assert not study.eligibility(candidate, ref)["all_criteria"]


def test_no_assessment_before_all_fold_decisions(tmp_path, monkeypatch):
    rows = {f"train_{i:03d}": {} for i in range(16)}
    panels = study.primary.prior.panels(set(rows))
    monkeypatch.setattr(study.primary.prior.base, "load_rows", lambda: rows)
    monkeypatch.setattr(
        study, "plan_for", lambda *args: {"panels": panels, "protocol": "toy"}
    )
    seen = []

    def fit_fold(name, **kwargs):
        seen.append(name)
        return sealed_write(tmp_path / "decisions" / f"{name}.json", {"fold": name})

    def assess(root, source, decisions, choices, rows):
        assert seen[-len(panels) :] == list(panels)
        assert set(choices["decisions"]) == set(decisions) == set(panels)
        assert sealed_read(tmp_path / "choices.json") == choices
        return {}

    monkeypatch.setattr(study, "fit_fold", fit_fold)
    monkeypatch.setattr(study, "assess", assess)
    result = study.run(tmp_path, workers=1)
    assert result == study.run(tmp_path, workers=1)
    assert not result["test_accessed"] and not result["official_validation_accessed"]


def test_reject_changes_to_omitted_lock(tmp_path):
    lock = sealed_write(tmp_path / "choices.json", {"decisions": {"fold0": "old"}})
    with pytest.raises(ValueError, match="decision lock"):
        study.assess(
            tmp_path, tmp_path, {"fold0": {"artifact_sha256": "NEW"}}, lock, {}
        )
