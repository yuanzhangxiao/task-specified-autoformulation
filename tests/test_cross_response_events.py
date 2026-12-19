"""An event with no matched pair cannot count as a successful comparison."""

import pytest

from scripts.cross_response import event_audit


def _panel():
    events = {}
    record = {"events": {}, "pairs": []}
    for k in ["a", "b", "c"]:
        events[k] = {"status": "forecast", "nmse": 0.01, "fold": "f"}
        record["events"][k] = {
            "excursions": {"y": {"timing_ok": True, "magnitude_ok": True}},
            "per_target": {"y": 0.01},
            "nmse": 0.01,
            "all_visible": True,
            "time_and_magnitude": True,
            "route": "warning",
        }
    record["pairs"].append(
        {
            "on": "a",
            "off": "b",
            "informative": True,
            "target": "y",
            "driver": "u",
            "observed": 1.0,
            "predicted": 1.0,
            "peak_time": 2.0,
            "rmse": 0.0,
            "rms": 1.0,
            "relative_rmse": 0.0,
            "adequate": True,
            "resolved": True,
            "changed_auxiliaries": ["q"],
            "shape": {
                "fitted_time": 2.0,
                "fitted_peak": 1.0,
                "magnitude_ok": True,
                "timing_ok": True,
            },
        }
    )
    return {"events": events, "checks": {"f": record}}


def test_one_contrast_two_events_and_one_no_evidence():
    events, pairs = event_audit._rows("untitled", _panel(), 0.1)
    report = event_audit.group(events)
    assert len(pairs) == 1 and report["issued"] == 3
    assert report["pair_checks"]["all"] == {"untested": 1, "all": 2}
    assert report["isolated_checks"]["all"] == {"untested": 3}


def test_missing_extremum_excludes_only_from_shape_claim():
    panel = _panel()
    ev = panel["checks"]["f"]["events"]["b"]
    ev.update(all_visible=False, excursions={"y": None})
    record = panel["checks"]["f"]["pairs"][0]
    record.update(resolved=False, changed_auxiliaries=[])
    events, _ = event_audit._rows("test", panel, 0.1)
    report = event_audit.group(events)
    assert report["issued"] == 3 and report["shape"] == 2
    assert report["isolated_checks"]["shape_and_error"] == {
        "some_missed": 1,
        "untested": 1,
    }


def test_mixing_pairs_across_folds_rejected():
    panel = _panel()
    panel["checks"]["f"]["pairs"][0]["on"] = "different_fold"
    with pytest.raises(ValueError, match="different folds"):
        event_audit._rows("test", panel, 0.1)
