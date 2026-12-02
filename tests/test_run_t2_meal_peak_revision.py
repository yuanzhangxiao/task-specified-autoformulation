"""Verify equal-budget continuation, fixed decisions and repeatable checkpoints."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_peak_revision as study


def test_requires_complete_decision_lock(tmp_path):
    lock = sealed_write(tmp_path / "choices.json", {"decisions": {"fold0": "old"}})
    with pytest.raises(ValueError, match="selection lock"):
        study.assess(tmp_path, {"fold0": {"artifact_sha256": "changed"}}, lock, {})


def test_locked_decisions_precede_omitted_events(tmp_path, monkeypatch):
    rows = {f"train_{i:03d}": {} for i in range(16)}
    panels = study.primary.prior.panels(set(rows))
    monkeypatch.setattr(study.primary.prior.base, "load_rows", lambda: rows)
    monkeypatch.setattr(
        study, "plan_for", lambda *args: {"protocol": "toy", "panels": panels}
    )
    seen = []

    def fit_fold(fold, **kwargs):
        seen.append(fold)
        return sealed_write(tmp_path / "decisions" / f"{fold}.json", {"fold": fold})

    def assess(root, decisions, choices, rows):
        assert seen[-len(panels) :] == list(panels)
        assert set(choices["decisions"]) == set(panels) == set(decisions)
        assert sealed_read(root / "choices.json") == choices
        return {}

    monkeypatch.setattr(study, "fit_fold", fit_fold)
    monkeypatch.setattr(study, "assess", assess)
    first = study.run(tmp_path, workers=1)
    assert first == study.run(tmp_path, workers=1)
    assert not first["official_validation_accessed"] and not first["test_accessed"]


def test_reject_endpoint_from_another_comparison():
    with pytest.raises(ValueError, match="requested hypothesis"):
        study.predict(
            "absorption_timing", {"family": "secretion", "mode": "timing"}, {}
        )
