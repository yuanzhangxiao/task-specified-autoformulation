"""Only a complete comparison can support a time or pruning claim."""

import pytest

from scripts import report_nonlinear_search as report
from scripts import run_nonlinear_search as trial
from tests.test_nonlinear_response import example


def test_report_validates_roster_audit_and_timings(tmp_path, monkeypatch):
    (tmp_path / "phase_c_trial").mkdir()
    monkeypatch.setattr(trial.intake.public, "events", lambda *_: example())
    monkeypatch.setattr(trial, "SIZES", (8,))
    monkeypatch.setattr(trial, "MAX_CELLS", 5)
    path = tmp_path / "transfer"
    trial.run(path, public=tmp_path)
    plan, results = report.read(path, "cases")
    timing = report.sealed_read(path / "timing.json")
    (item,) = report.paired(plan, results, timing)
    assert item["total"] == 81
    with pytest.raises(ValueError, match="mismatched"):
        report.paired(plan, results, dict(timing, results="foreign"))
    results["cases"][0]["grid"]["8"]["screen"]["loss"] += 1
    with pytest.raises(ValueError, match="Invalid"):
        report.paired(plan, results, timing)


def test_local_bounds_never_mark_unrestricted_search_skippable():
    b = {
        "radius": 1,
        "trace": [0, 0.8],
        "contains_retained": True,
        "probes": 1,
        "unbounded_samples": 0,
        "additional_failed": False,
    }
    case = {
        "toy/fold-0": {"start": 0.1, "variants": [{"global_floor": 0, "boxes": [b]}]}
    }
    plan = {
        "scope": "bounded_sensitivity_only",
        "prefix": None,
        "radii": [1],
        "cells": 3,
    }
    assert "zero additional" in report.regions(plan, case)
    with pytest.raises(ValueError, match="full-horizon"):
        report.regions(dict(plan, prefix=5), case)


def test_competitions_keep_ties_and_compare_identical_target_only():
    p = {"cases": [["x", "y", "a"], ["w", "y", "b"], ["x", "other", "c"]]}
    plan = {"data": {"task": p, "duplicate": p}}
    records = [
        {
            "objective": k,
            "local": {"loss": value},
            "continuous": {
                "trace": [[1, value - 0.1, value], [5, value, value]],
                "cells": 5,
            },
        }
        for k, value in [("a", 1), ("b", 2)]
    ]
    (row,) = report.competitions(plan, records)
    assert row["cost"] == 6 and row["full"] == 10 and row["winner"] == "x"
    records[1]["continuous"]["trace"] = [[1, 0, 2], [5, 1, 2]]
    (row,) = report.competitions(plan, records)
    assert row["winner"] == "Unresolved" and row["cost"] == 10
