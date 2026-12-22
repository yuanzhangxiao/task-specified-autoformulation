"""Only failures that were measurable on the training subset can recur."""

import pytest

from scripts.feature_revision import recurrence


def _report(events, specs):
    return {
        "events": dict.fromkeys(events),
        "failed": [],
        "shapes": [
            {
                "row": i,
                "output": j,
                "tests": {k: {"ok": v} for k, v in tests.items()},
            }
            for i, j, tests in specs
        ],
    }


def _packet():
    return {
        "targets": ["u", "v"],
        "rows": ["c"],
        "arms": {"incumbent": "base", "same": "base", "repair": "new"},
        "scores": {
            name: _report(
                ["c"],
                [
                    (0, 0, {"high_level": ok, "high_extreme": ok, "high_time": True}),
                    (0, 1, {"high_time": not ok, "low_time": False}),
                ],
            )
            for name, ok in [("base", False), ("new", True)]
        },
    }


def test_count_history_on_same_output_and_whole_feature_only():
    parent = _report(
        ["a", "b"],
        [
            (0, 0, {"high_level": False, "high_extreme": False, "high_time": False}),
            (1, 0, {"high_level": True, "high_extreme": False}),
            (0, 1, {"high_time": True}),
        ],
    )
    rows = recurrence.classify({"report": parent}, _packet())
    assert recurrence.summarize(rows) == {
        "repeated": {"total": 1, "missed": 1, "repair_gained": 1},
        "once": {"total": 1, "missed": 0},
        "none": {"total": 1, "missed": 0, "repair_lost": 1},
        "unmeasured": {"total": 1, "missed": 1},
    }
    assert next(r for r in rows if r["category"] == "repeated")["misses"] == 2
    assert {x["category"] for x in recurrence.classify(None, _packet())} == {
        "unavailable"
    }


def test_reject_reused_event_missing_forecast_or_changed_tests():
    report = _report(["c"], [])
    with pytest.raises(ValueError, match="fitting data"):
        recurrence.classify({"report": report}, _packet())
    packet = _packet()
    packet["scores"]["new"]["failed"] = [0]
    with pytest.raises(ValueError, match="Incomplete forecast"):
        recurrence.classify(None, packet)
    packet = _packet()
    packet["scores"]["new"]["shapes"].pop()
    with pytest.raises(ValueError, match="Different observable"):
        recurrence.classify(None, packet)
