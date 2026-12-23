"""Check unit conversions and input order without another assessment."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.constructed_assessment import portability, task, trial
from tests.test_constructed_task import packet


def test_rotated_query_keeps_the_same_input_and_time_units():
    p = packet(query=2, memory=True)
    original = deepcopy(p)
    q, names = portability.transform(p, rotate=True)
    assert p == original
    assert q["query"] == 0 and names["x0"] == "x2"
    assert np.array_equal(q["time"], 8 * np.asarray(p["time"]))
    for stage in ("a", "b"):
        assert np.array_equal(
            np.asarray(q[stage]["x"])[:, 0], np.asarray(p[stage]["x"])[:, 2] * 8
        )
    assert "y" not in q["b"]


def test_training_search_unit_invariance_and_no_queried_outcome_leak(tmp_path):
    cfg = task.settings()
    public = packet(memory=True)
    given = task.prepare(public, cfg)
    issued = trial.issue(given, cfg).record
    stats = portability.compare(public, issued, cfg, rotate=False)
    assert stats["menu"] and stats["same_candidates"] and stats["same_leader"]
    assert stats["common"] == 9 and stats["max_score_delta"] == 0.0
    saved = ("anonymous", public, issued, cfg, tmp_path, "frozen")
    key, row = portability._case(saved)
    assert key == "anonymous" and row["units"] == stats
    assert portability._case(saved)[1] == row
    assert portability.summarize([stats, stats])["common"] == 18
    with pytest.raises(ValueError, match="differs"):
        portability._case((*saved[:-1], "different"))
    with pytest.raises(ValueError):
        portability.compare(public | {"b": public["a"]}, issued, cfg, rotate=True)
    with pytest.raises(ValueError, match="background"):
        portability.compare(public, issued | {"background": {}}, cfg, rotate=True)


def test_both_panels_must_share_the_same_duplicate_column():
    from scripts.constructed_assessment import verify

    x = packet(query=1)
    assert not verify.duplicate(x)
    for event in x["a"]["x"]:
        event[0] = event[1].copy()
    for event in x["b"]["x"]:
        event[2] = event[1].copy()
    assert not verify.duplicate(x)
    for event in x["b"]["x"]:
        event[0] = event[1].copy()
    assert verify.duplicate(x)
    support = {
        "units": {"same_candidates": True},
        "rotate": {"same_candidates": True, "same_leader": False},
    }
    report = verify.portability_summary(
        {"t": support}, {"t"}, {"t": {"keep": list("NCH")}}
    )
    assert report["identical"]["changed_leader_with_rotation"] == 1
    assert report["identical"]["no_exclusion"] == 1
    with pytest.raises(ValueError, match="roster"):
        verify.portability_summary({"t": support}, {"absent"}, {"t": {}})
