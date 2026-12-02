"""Check omitted-event denominators and separation from the selection-only audit."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_t2_witness_revision as report


def test_omitted_counts_follow_fold_choice_and_assess_only_applicable_events():
    folds = {
        "f": ({"decisions": {"primary": {"expanded": {"chosen": "x"}}}}, {}),
        "g": ({"decisions": {"primary": {"expanded": {"chosen": "parent"}}}}, {}),
    }
    summary = {
        "groups": {"a": "meal_only", "b": "no_meal"},
        "events": {
            "a": {"fold": "f", "scores": {"parent": False, "x": True}},
            "b": {"fold": "g", "scores": {"parent": None, "x": False}},
        },
    }
    assert report.omitted(folds, summary, "meal_only", "parent") == [False]
    assert report.pass_count(report.omitted(folds, summary, "all", "expanded")) == "1/1"
    assert report.pass_count([None]) == "—"


def test_selection_only_audit_rejects_forecast_scores(tmp_path):
    sealed_write(
        tmp_path / "screen-audit.json",
        {"plan": "p", "choices": "c", "omitted_events_scored": 1},
    )
    with pytest.raises(ValueError, match="untouched assessment"):
        report.screen_audit(tmp_path, {"artifact_sha256": "p"}, {"choices": "c"})
