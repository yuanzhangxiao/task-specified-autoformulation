"""Coverage and pairwise checks use different denominators."""

import pytest

from scripts.cross_response import retrospective as rt


def test_event_clarity():
    row = {
        "trajectory_id": "a",
        "time": [0, 1, 2],
        "targets": {"v": [2, 4, 3], "z": [1, 1, 1]},
    }
    record = {
        "status": "forecast",
        "route": "warning",
        "fold": "k",
        "event": "a",
        "predicted": row["targets"],
        "per_target": {"v": 0, "z": 0},
        "nmse": 0,
    }
    report = rt.check_omitted([row], {"a": record}, {}, {"v": 1, "z": 1})
    counts = rt.counts([report])
    assert counts["issued"] == counts["event_mean"] == 1
    assert (
        counts["visible_on_all_targets"]
        == counts["time_and_magnitude_all_observable"]
        == counts["pair_outputs"]
        == 0
    )
    assert report["events"]["a"]["excursions"]["z"] is None
    assert report["events"]["a"]["excursions"]["v"]["fitted_time"] == 1


def test_never_mix_complements():
    with pytest.raises(ValueError, match="different fits"):
        rt.check_omitted([], {"k": {"fold": "one"}, "v": {"fold": "two"}}, {}, {})
