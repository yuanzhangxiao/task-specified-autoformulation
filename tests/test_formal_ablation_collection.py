"""Keep pre-committed observations and forecasts aligned in the report."""

import pytest

from scripts.formal_ablations import collection as c


def test_preserve_raw_samples_and_group_signals():
    series = c.Series()
    assert series.add([1, 2]) == series.add([1.0, 2.0])
    assert series.add([1, 2.000000000000001]) == 1
    for faulty in ([1], [0, float("nan")]):
        with pytest.raises(ValueError):
            series.add(faulty)


def test_forecast_export_requires_same_observations_and_scores():
    series = c.Series()
    sample = {"schedule": {"time": [0, 2]}, "slot": "1"}
    truth = {"slot": "1", "event": "e", "targets": {"z": [1, 2]}}
    events = c._batch([sample], [truth], series.add, ["z"])
    with pytest.raises(ValueError):
        c._batch([sample], [truth | {"slot": "2"}], series.add, ["z"])
    with pytest.raises(ValueError):
        c._batch([sample] * 2, [truth] * 2, series.add, ["z"])
    item = {"events": [{"id": "e", "loss": {"z": 1}}]}
    row = {"event": "e", "per_target": {"z": 1}, "predicted": {"z": [1, 3]}}
    report = {
        "events": [row],
        "diagnostics": {
            "targets": ["z"],
            "shapes": [{"row": 0, "output": 0, "tests": {"end": {"ok": False}}}],
        },
    }
    c._append(events, "left", report, item, series.add)
    event = events[0]
    assert event["criteria"]["left"]["z"]["groups"]["end"]["missed"] == ["end"]
    assert series.rows[event["forecasts"]["left"]["z"]] == [1, 3]
    with pytest.raises(ValueError):
        c._append(events, "left", report, item, series.add)
    row["per_target"]["z"] = 2
    with pytest.raises(ValueError):
        c._append(events, "right", report, item, series.add)
