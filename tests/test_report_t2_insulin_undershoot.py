from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.report_t2_insulin_undershoot import official_curves, paired_dips


def test_dip_summary_uses_all_paired_events_including_false_positives():
    events = {
        "a": {
            "revised": {
                "observed_depth": 2.0,
                "predicted_depth": 1.3,
                "captured": True,
                "false_positive": False,
                "error_at_observed_nadir": -2.0,
            }
        },
        "b": {
            "revised": {
                "observed_depth": 0.0,
                "predicted_depth": 1.6,
                "captured": False,
                "false_positive": True,
                "error_at_observed_nadir": 1.0,
            }
        },
    }
    results = paired_dips(events, "revised")
    assert (
        results["observed_dips"]
        == results["captured"]
        == results["false_positives"]
        == 1
    )
    assert results["observed_nadir_mae"] == 1.5
    assert results["undershoot_depth_mae"] == pytest.approx(1.15)
    assert paired_dips({}, "revised") == {"events": 0}


def test_plotted_forecasts_must_agree_with_the_scored_receipts(tmp_path: Path):
    event = "val_000"
    summary = {"common_events": [event], "arms": {}}
    for a in ("parent", "revised"):
        dest = tmp_path / a
        forecast = sealed_write(
            dest / "forecasts" / f"{event}.json",
            {"time": [0, 1], "predicted": {"I": [25, 24]}},
        )
        score = sealed_write(
            dest / "scores" / f"{event}.json",
            {
                "observed": {"I": [25, 23]},
                "forecast_sha256": forecast["artifact_sha256"],
            },
        )
        summary["arms"][a] = {"score_receipts": {event: score["artifact_sha256"]}}
    assert official_curves(tmp_path, summary)[event]["revised"]["I"] == [25, 24]
    summary["arms"]["revised"]["score_receipts"][event] = "replaced"
    with pytest.raises(ValueError, match="paired score"):
        official_curves(tmp_path, summary)
