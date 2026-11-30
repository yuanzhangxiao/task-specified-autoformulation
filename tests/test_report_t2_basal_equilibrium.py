from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.report_t2_basal_equilibrium import validation_curves


def test_report_plots_only_the_forecast_paired_with_the_score(tmp_path: Path):
    summary = {"common_events": ["val_000"], "arms": {}}
    for arm in ("parent", "basal"):
        fc = sealed_write(
            tmp_path / arm / "forecasts/val_000.json",
            {
                "time": [0, 1],
                "meal_rate": [0, 0],
                "predicted": {"I": [25, 25]},
            },
        )
        score = sealed_write(
            tmp_path / arm / "scores/val_000.json",
            {
                "forecast_sha256": fc["artifact_sha256"],
                "observed": {"I": [25, 26]},
            },
        )
        summary["arms"][arm] = {"score_receipts": {"val_000": score["artifact_sha256"]}}
    record = validation_curves(tmp_path, summary)["val_000"]
    assert record["basal"]["I"] == [25, 25]
    assert record["observed"]["I"] == [25, 26]
    summary["arms"]["basal"]["score_receipts"]["val_000"] = "different"
    with pytest.raises(ValueError, match="paired assessment"):
        validation_curves(tmp_path, summary)
