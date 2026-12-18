from copy import deepcopy

import pytest

from scripts import report_revision_comparison as report


def _case():
    arm = {
        "failed": 0,
        "folds": {
            "full": {"review": "verified", "route": "warning"},
            "fold-0": {"review": None, "route": "abstain"},
        },
        "excursion_misses": 2,
        "decision": {"issued": {"worst_nmse": 0.03}},
        "issued_landmarks": {"signal": {"peak": {"missing": 1}, "dip": {"missing": 1}}},
    }
    comparison = {
        "paired": 4,
        "mean_delta_nmse": -1e-5,
        "lost": [],
        "gained": [],
        "per_target_delta_nmse": {"signal": -1e-5},
    }
    return {
        "arms": {"control": arm, "revision": deepcopy(arm)},
        "paired": {"revision_minus_control": comparison},
    }


def test_smaller_mean_cannot_hide_regressions():
    case = _case()
    assert report.reasons(case, "control") == []
    new = case["arms"]["revision"]
    new["excursion_misses"] = 3
    new["decision"]["issued"]["worst_nmse"] = 0.04
    new["issued_landmarks"]["signal"]["peak"]["missing"] = 2
    case["paired"]["revision_minus_control"]["per_target_delta_nmse"]["signal"] = 1e-7
    assert set(report.reasons(case, "control")) == {
        "more_missing/signal/peak",
        "more_events_with_missed_extrema",
        "worst",
        "target/signal",
    }


@pytest.mark.parametrize("reason", ["coverage_or_failure", "mechanism", "mean"])
def test_unchanged_coverage_and_gate_checks(reason):
    case = _case()
    after = case["arms"]["revision"]
    comparison = case["paired"]["revision_minus_control"]
    if reason == "mechanism":
        after["folds"]["full"]["review"] = "unavailable"
    if reason == "coverage_or_failure":
        comparison["lost"] = ["example"]
    if reason == "mean":
        comparison["mean_delta_nmse"] = 0.01
    assert report.reasons(case, "control") == [reason]
