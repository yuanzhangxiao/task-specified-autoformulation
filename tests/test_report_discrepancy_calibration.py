"""Keep posterior sensitivity distinct from predictive scores."""

import pytest

pytest.importorskip("matplotlib")

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_discrepancy_calibration as report


def test_missing_support_and_deleting_one_event():
    joint = [0.5, 0.99, 0.99, 1.0]
    shared = {
        "all_once": joint,
        "log_odds": [9.0, 8.0, None],
        "checks": [{"before": [0.5, 0.99, 0.2, 1.0]}],
    }
    fold = {
        "claims": [
            {"kind": "input", "source": x, "target": ""} for x in ("a", "b", "c")
        ],
        "methods": {"shared": {"pattern": shared}},
        "coarse": {
            "4": shared,
            "16": {"all_once": [0.5, 0.001, 0.99, 1.0], "log_odds": [-9.0, 7.0, None]},
        },
        "worst_error": [{}] * 3,
    }
    rows = report.sensitivity({"fold": fold})
    assert [r["full"] for r in rows] == ["Reversal", "Support", "No rival"]
    assert [r["reduced"] for r in rows] == ["Reversal", "Unresolved", "No rival"]


def test_weights_events_equally():
    def fold(n, hit):
        stats = dict.fromkeys(
            ("point_coverage", "mean_covered", "mean_width", "mean_interval_score"), hit
        )
        checks = [{"outputs": [stats] * n, "log_score": hit}]
        return {"methods": {"law": {"pattern": {"checks": checks}}}}

    folds = {
        "first": fold(1, 1.0),
        "second": fold(3, 0.0),
        "third": {"status": "no_model"},
    }
    summary = report.aggregate(folds, "law")
    assert summary["n"] == 2
    assert summary["mean_covered"] == 0.5


def test_report_rejects_unrelated_plan(tmp_path):
    sealed_write(tmp_path / "plan.json", {"training_only": True})
    sealed_write(tmp_path / "results.json", {"plan": "different"})
    with pytest.raises(ValueError, match="Mismatched"):
        report.read(tmp_path)
