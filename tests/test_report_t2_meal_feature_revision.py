"""Check overlapping and isolated shape failures and the strict peak comparison."""

import pytest

from scripts import report_t2_meal_feature_revision as report


def _event(passed, **checks):
    return {
        "meal_count": 1,
        "all_prominent_peaks": passed,
        "checks": {"timing": True, "rise": True, "late_change": True, "endpoint": True}
        | checks,
    }


def test_fold_counts_keep_late_and_peak_type_distinct():
    events = {
        "a": _event(True, timing=False),
        "b": _event(False, split_peaks=False, endpoint=False),
        "c": _event(True, late_change=False, endpoint=False),
        "d": _event(True),
    }
    result = report.describe(events, list(events))
    assert result["failed"] == ["a", "b", "c"]
    assert result["passed"] == ["d"]
    assert result["any_late"] == ["b", "c"]
    assert result["only_late"] == ["c"]
    assert result["misses"]["peaks"] == ["b"]
    assert result["misses"]["timing"] == ["a"]


def test_require_applicable_meal_only_cohort():
    events = {"a": _event(True) | {"meal_count": 0}, "b": _event(True)}
    assert report.failures(events["a"]) == set()
    for ids in (["a", "b"], ["b", "b"], []):
        with pytest.raises(ValueError, match="distinct meal"):
            report.describe(events, ids)
