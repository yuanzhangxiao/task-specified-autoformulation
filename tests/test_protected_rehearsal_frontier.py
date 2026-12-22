"""Compare simplification rules using the same admitted checkpoints."""

from copy import deepcopy

import pytest

from scripts.protected_rehearsal import frontier, run
from tests.test_protected_rehearsal_audit import solved


def _item(tag, score, responds, on_time, kind):
    r = {
        "shapes": [{"row": 0, "output": 0, "tests": {"time": {"ok": on_time}}}],
        "landmarks": [
            {
                "trajectory_id": "e",
                "target": "z",
                "observed_pair": True,
                "reversal_retained": responds,
            }
        ],
        "contrasts": {"scope": "training", "pairs": []},
        "reasons": [],
        "nmse": score,
    }
    return {
        "id": tag,
        "model": {"terms": []},
        "route": {"kind": kind} if kind else None,
        "review": {"report": r},
    }


def test_fixed_band_and_nested_minima():
    best = _item("best", 0.01, True, True, "both")
    short = _item("one", 0.0102, False, False, None)
    middle = _item("two", 0.0103, True, False, "direct")
    good = _item("three", 0.0104, True, True, "lag")
    expired = _item("four", 0.0106, True, True, None)
    review = frontier.inspect([short, best, good, middle, expired])
    assert [review[k]["choice"] for k in frontier.LEVELS] == [
        "one",
        "two",
        "three",
        "best",
    ]
    assert [review[k]["eligible"] for k in frontier.LEVELS] == [4, 3, 2, 1]
    assert review["features"]["gained"] == ["feature/0/0/time"]
    assert not review["features"]["lost"]
    stats = frontier.summarize({"sample": review, "unavailable": None})
    assert stats["assessed"] == 1 and stats["total"] == 2
    assert stats["scores"]["features"]["retained"] == 1
    assert stats["scores"]["simple"]["retained"] == 0
    assert stats["scores"]["features"]["changed"] == 1
    assert frontier.summarize({"absent": None})["scores"]["features"]["mean"] is None
    with pytest.raises(ValueError, match="No admitted"):
        frontier.inspect([])


def test_reconstruction_verifies_decisions(tmp_path, monkeypatch):
    value = solved(tmp_path, monkeypatch, "lag")[0]
    from scripts.graph_release import locks

    value = locks.plain(value | {"receipts": run.receipts(tmp_path)})
    choices = frontier.recover(tmp_path, value)
    report = frontier.inspect(choices)
    for k in ("simple", "expanded"):
        assert report[k]["choice"] == value["stages"][k]["id"]
    changed = deepcopy(value)
    changed["profiles"]["pool"][0]["nmse"] += 1
    with pytest.raises(ValueError, match="Changed equation shortlist"):
        frontier.recover(tmp_path, changed)
    changed = deepcopy(value)
    changed["stages"]["simple"] = dict(value["stages"]["simple"], id="other")
    with pytest.raises(ValueError, match="Different equation choice"):
        frontier.recover(tmp_path, changed)
