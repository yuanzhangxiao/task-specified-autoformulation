"""The diagnostic fits, alternatives and operational forecasts have distinct roles."""

import pytest

from scripts.verification_feedback import tables


def test_missing_sibling_cannot_replace_an_operational_prediction():
    first = {
        "system": "first",
        "panel": "p",
        "method": "worked",
        "role": "forecast",
        "grade": "supported",
        "endorsed": True,
        "fallbacks": 0,
        "train": 0.1,
        "validation": 0.2,
    }
    other = first | {
        "system": "second",
        "grade": "unresolved",
        "endorsed": False,
        "train": 0.5,
        "validation": 1.0,
    }
    separate = first | {"system": "second", "role": "alternative"}
    keys = {"first", "second"}
    with pytest.raises(ValueError):
        tables.main_scores([first, separate], keys)
    with pytest.raises(ValueError):
        tables.main_scores([first, other, first], keys)
    (m,) = tables.main_scores([first, other, separate], keys)
    assert m["mean_validation"] == 0.6 and m["mean_train"] == 0.3
    assert m["endorsed"] == m["unresolved"] == 1


def test_conditioning_groups_can_overlap():
    rows = [
        {"operational": True, "route": False, "stratum": "unresolved"},
        {"operational": False, "route": True, "stratum": "conflicting"},
    ]
    groups = tables.scopes(rows)
    assert len(groups["all"]) == 2
    assert groups["best_unresolved"] == groups["operational"]
    assert groups["best_conflicting"] == groups["missing_route"]


def test_unrecorded_time_remains_missing_and_reuse_is_counted(tmp_path):
    rec = {
        "recipe": "aa",
        "packet": "qq",
        "system": "x",
        "receipt": "pin",
        "calls": 10,
        "whole": 9,
        "window": 1,
        "audit_integrations": 11,
    }
    (single,) = tables.runtime(tmp_path, [rec, rec])
    assert single["charges"] == 2 and single["calls"] == 10
    assert single["seconds"] is None
    with pytest.raises(ValueError):
        tables.runtime(tmp_path, [rec, rec | {"receipt": "different"}])


def test_exports_are_immutable_on_resume(tmp_path):
    r = {"ledger": [{"z": "a", "x": {"r": 2}}, {"z": "b", "y": 5}]}
    assert tables.write(tmp_path, r) == tables.write(tmp_path, r)
    with pytest.raises(ValueError):
        tables.write(tmp_path, {"ledger": list(reversed(r["ledger"]))})


def test_numerical_failures_do_not_receive_a_scientific_assessment():
    incomplete = {"eligible": False, "lost_checks": None}
    correct = {"eligible": True, "lost_checks": 1}
    assert tables.total([incomplete, correct], "lost_checks") == 1
    with pytest.raises(ValueError):
        tables.total([incomplete | {"eligible": True}], "lost_checks")
