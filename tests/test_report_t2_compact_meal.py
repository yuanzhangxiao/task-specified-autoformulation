"""Meal shape errors and scoring cohorts are independently reproducible."""

from copy import deepcopy

import pytest

from scripts import report_t2_compact_meal as report
from tests.test_report_t2_meal_history_revision import toy_receipt


def test_failure_labels_separate_single_meal_extra_peak_and_peak_timing():
    event = {"meal_count": 1, "checks": {"rise": False}, "all_prominent_peaks": False}
    assert report.event_failures(event) == ["Peak rise", "Prominent peaks"]
    event["meal_count"] = 2
    event["checks"]["split_peaks"] = False
    assert report.event_failures(event) == ["Peak rise", "Split-meal peaks"]
    assert report.event_failures({"meal_count": 0}) == []


def test_audit_checks_cohorts_and_each_stored_target():
    ids = ("train_000", "train_003", "train_015")
    curves = {k: toy_receipt(k, "assessment") for k in ids}
    groups = report.group_ids(curves)
    assert groups["fasting"] == ["train_000"] and groups["meal_only"] == ["train_003"]
    assert groups["infused"] == ["train_015"] and groups["all"] == list(ids)
    ledger = {
        k: report.trial.measure(
            r | {"targets": r["observed"]}, r["predictions"]["selected"], r["variances"]
        )
        for k, r in curves.items()
    }
    original = {
        "selected": {
            "events": ledger,
            "metrics": report.trial.aggregate(ledger),
            "meal_only": report.trial.aggregate({"train_003": ledger["train_003"]}),
        }
    }
    assert report.audit_role(curves, original)["selected"]["all"]["nmse"] == 0
    changed = deepcopy(original)
    changed["selected"]["events"]["train_003"]["nmse"] = 4
    with pytest.raises(ValueError, match="Cannot reproduce"):
        report.audit_role(curves, changed)
