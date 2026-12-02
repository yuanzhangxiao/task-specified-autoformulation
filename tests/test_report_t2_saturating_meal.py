"""Trace a data-dependent forecast and guard against mismatched nomination receipts."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_t2_saturating_meal as report


def test_automatic_score_resolves_each_fold_choice_and_group():
    events = {"scores": {"linear": 2, "saturate_meal": 1, "saturate_glucose": 3}}
    data = {
        "decisions": {
            "a": {"chosen_arm": "linear"},
            "b": {"chosen_arm": "saturate_meal"},
        },
        "events": {"omitted": {"a": {"1": events, "3": events}, "b": {"2": events}}},
        "groups": {"1": "meal_only", "2": "meal_only", "3": "no_meal"},
    }
    assert report.events_for(data, "omitted", "automatic") == [2, 1]
    assert report.events_for(data, "omitted", "saturate_glucose", "all") == [3, 3, 3]


def test_report_requires_sealed_nomination_and_matching_decision(tmp_path):
    split = {
        "fit_ids": ["train_0"],
        "selection_ids": ["train_1"],
        "assessment_ids": ["train_2"],
    }
    plan = sealed_write(tmp_path / "plan.json", {"panels": {"a": split}})
    key = plan["artifact_sha256"]
    n = sealed_write(
        tmp_path / "nominations/a.json",
        {
            "inputs": {"plan": key},
            "value": {"fitting_ids": split["fit_ids"], "decision": "retain_linear"},
        },
    )
    d = sealed_write(
        tmp_path / "decisions/a.json",
        split
        | {
            "plan": key,
            "nomination_receipt": n["artifact_sha256"],
            "nomination": "retain_linear",
            "selection": {},
            "chosen_arm": "linear",
            "reason": "No fitting-evidence nomination",
        },
    )
    cs = sealed_write(
        tmp_path / "choices.json",
        {"plan": key, "decisions": {"a": d["artifact_sha256"]}},
    )
    summary = {
        "plan": key,
        "choices": cs["artifact_sha256"],
        "protocol": report.run.PROTOCOL,
        "test_accessed": False,
        "official_validation_accessed": False,
        "decisions": {"a": d},
    }
    sealed_write(tmp_path / "summary.json", summary)
    assert report.verified(tmp_path)[2]["a"]["decision"] == "retain_linear"
    corrupted = deepcopy(summary)
    corrupted["decisions"]["a"]["chosen_arm"] = "saturate_glucose"
    (tmp_path / "summary.json").unlink()
    sealed_write(tmp_path / "summary.json", corrupted)
    with pytest.raises(ValueError, match="frozen fold"):
        report.verified(tmp_path)


def test_peak_list_and_height_count_are_matched():
    assert report.peak_list([89, 131], [306.5, 295.5]) == "89 (306.5), 131 (295.5)"
    with pytest.raises(ValueError):
        report.peak_list([89, 131], [306.5])
