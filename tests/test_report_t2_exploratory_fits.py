"""Check paired whole-schedule comparisons and source provenance."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_t2_exploratory_fits as report


def test_paired_verdict_counts_and_held_folds():
    policies = {"screened": {"chosen": "old"}, "exploratory": {"chosen": "new"}}
    dec = {
        "f0": {"choices": policies},
        "f1": {
            "choices": {"screened": {"chosen": "old"}, "exploratory": {"chosen": "old"}}
        },
    }
    events, groups = {}, {}
    for i, (fold, group, a, b) in enumerate(
        [
            ("f0", "meal_only", True, False),
            ("f0", "meal_only", False, True),
            ("f1", "meal_only", True, False),
            ("f0", "no_meal", None, None),
        ]
    ):
        events[i] = {"fold": fold, "scores": {"old": {"peak": a}, "new": {"peak": b}}}
        groups[i] = group
    summary = {"events": events, "groups": groups}
    pairs = report.paired_scores(dec, summary, "exploratory", "meal_only")
    assert list(pairs) == [0, 1, 2]
    assert report.transitions(pairs.values(), "peak") == {
        "gained": 1,
        "lost": 1,
        "same": 1,
        "assessed": 3,
    }
    assert (
        report.transitions(
            report.paired_scores(dec, summary, "exploratory").values(), "peak"
        )["assessed"]
        == 3
    )
    with pytest.raises(ValueError, match="applicability"):
        report.transitions([({"peak": None}, {"peak": True})], "peak")


def test_report_rejects_unbound_allocation(tmp_path):
    plan = sealed_write(tmp_path / "plan.json", {"panels": {}})
    sealed_write(
        tmp_path / "allocations.json", {"plan": plan["artifact_sha256"], "folds": {}}
    )
    sealed_write(
        tmp_path / "choices.json",
        {"plan": plan["artifact_sha256"], "allocations": "wrong"},
    )
    sealed_write(tmp_path / "summary.json", {"events": {}})
    with pytest.raises(ValueError, match="training-only"):
        report.read(tmp_path)


def test_three_of_four_keeps_unassessed_and_full_pass_separate():
    passed = dict.fromkeys(report.JOINT_CHECKS, True)
    rows = {
        "all": passed,
        "one_missing": passed | {"joint_timing": False},
        "unassessed": passed | {"recovery_pass": None},
        "two_missing": passed | {"peak_pass": False, "height_pass": False},
    }
    assert report.near_misses(rows) == {"joint_timing": ["one_missing"]}
