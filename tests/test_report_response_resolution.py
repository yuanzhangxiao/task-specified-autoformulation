"""Protect report denominators for the nested resolution comparison."""

import pytest

pytest.importorskip("matplotlib")

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_response_resolution as report


def test_only_eligible_events_enter_the_nested_comparison():
    def fold(loss, n):
        record = dict.fromkeys(
            (
                "rmse",
                "level",
                "peak_magnitude",
                "peak_time",
                "terminal",
                "window_log_score",
            ),
            loss,
        )
        record["missing_peak"] = 0
        arm = {
            "selection": [{"stage": "8" if n > 2 else None}] * n,
            "predictive": {
                "8": [record] * n,
                "full": [record | {"rmse": loss / 2}] * n,
            },
        }
        return {"arms": {"pattern": arm}}

    f = {"first": fold(0.2, 3), "second": fold(0.8, 2)}
    assert report.predictive(f, "8")["rmse"] == pytest.approx(0.44)
    assert report.predictive(f, "8", nested=True)["rmse"] == pytest.approx(0.2)
    assert report.predictive(f, "selected")["n"] == 3
    assert report.predictive(f, "full", nested=True)["rmse"] == pytest.approx(0.1)


def test_mismatched_plan_is_rejected(tmp_path):
    sealed_write(tmp_path / "plan.json", {"training_only": True})
    sealed_write(tmp_path / "results.json", {"plan": "invalid"})
    with pytest.raises(ValueError, match="Unexpected"):
        report.read(tmp_path)
