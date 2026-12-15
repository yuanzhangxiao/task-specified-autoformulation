"""Verify paired training events, alignment checks and the disposal figures."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import report_cascade_disposal as chart


def _fixture():
    y = 3 + np.sin(chart.TIME / 30)
    rows = [
        {
            "trajectory_id": key,
            "time": chart.TIME.tolist(),
            "observed": {k: y.tolist() for k in chart.CHANNELS},
            "predicted": {k: (1.1 * y).tolist() for k in chart.CHANNELS},
        }
        for key in chart.EVENTS
    ]
    result = {name: deepcopy(rows) for name in chart.NAMES}
    for start in ("A", "B"):
        for row in result[f"Repaired {start}"]:
            row["predicted"]["U"] = (0.96 * y).tolist()
    return result


def test_both_starts_and_shared_forecasts(tmp_path):
    pytest.importorskip("matplotlib")
    display = _fixture()
    display["Repaired B"].reverse()
    event = chart.align(display)["train_005"]
    assert "Repaired" not in chart.series(event["Gp"], "A")
    assert "Repaired" in chart.series(event["U"], "B")
    chart.render(display, tmp_path)
    assert {p.name for p in tmp_path.glob("*.png")} == {
        "meal150.png",
        "meal150-B.png",
        "disposal-all.png",
        "disposal-all-B.png",
    }


@pytest.mark.parametrize("issue", ["roster", "start", "clock", "observed", "invalid"])
def test_reject_incomparable_records(issue):
    display = _fixture()
    event = display["Repaired A"][0]
    if issue == "roster":
        event["trajectory_id"] = "validation_001"
    if issue == "start":
        del display["Cascade B"]
    if issue == "clock":
        event["time"][1] = 0.0
    if issue == "observed":
        event["observed"]["U"][7] = 1.0
    if issue == "invalid":
        event["predicted"]["Gp"][7] = np.nan
    with pytest.raises(ValueError):
        chart.align(display)


def test_matched_glucose_replay_requires_both_starts():
    original = {"artifact_sha256": "old", "display": _fixture()}
    plan = {"source": "old", "artifact_sha256": "next"}
    report = {
        "plan": "next",
        "agreement": {"event": {"within_five_percent": True}},
        "results": {
            "event": {
                "Cascade " + s: {
                    "review": {"issues": [], "curves": [s]},
                    "at_terminal": True,
                }
                for s in ("A", "B")
            }
        },
    }
    display = chart.after_glucose(original, plan, report)
    assert display["Repaired B"] == ["B"]
    assert original["display"]["Repaired B"] != ["B"]
    report["results"]["event"]["Cascade A"]["review"]["issues"].append("landmarks")
    with pytest.raises(ValueError):
        chart.after_glucose(original, plan, report)
    report["plan"] = "other"
    with pytest.raises(ValueError):
        chart.after_glucose(original, plan, report)
