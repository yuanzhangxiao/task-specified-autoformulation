"""Receipts and matched scoring tests using numeric summaries only."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.orion_support import panel


def test_initial_value_exact_and_signed_peak_delay():
    y = np.array([20.0, 1.0, 3.0, 1.0])
    t = np.array([0.0, 1.0, 2.5, 4.0])
    c = {"predicted": [20.0, 3.0, 1.0, 1.0], "gap": 0.0, "review": False}
    s = panel.metrics(c, t, y, 2.0, 1.0)
    assert s["nmse"] == pytest.approx(2 / 3)
    assert s["common"] == pytest.approx(8 / 3)
    assert s["bias"] == 0 and s["delay"] == -1.5
    c["predicted"][0] += 1
    with pytest.raises(ValueError, match="Invalid forecast"):
        panel.metrics(c, t, y, 2.0, 1.0)
    assert panel.metrics({"failure": "mesh"}, t, y, 2.0, 1.0) == {"failure": "mesh"}


def test_no_averaging_away_rejections_or_review():
    v = {
        "nmse": 2,
        "common": 3,
        "training": 1,
        "review": False,
        "gap": 0.0,
        "terms": ["speed/Q"],
    }
    row = dict.fromkeys(panel.ARMS, v)
    events = {
        "A": row,
        "B": {**row, "hindsight": {"failure": "mesh"}},
        "C": {**row, "clean": {**v, "review": True}},
        "D": {**row, "clean": {**v, "nmse": 1, "terms": []}},
    }
    s = panel.summarize(events)
    assert s["hindsight"]["mean"] is None and s["hindsight"]["failed"] == 1
    assert s["clean"]["mean"] is None and s["clean"]["review"] == 1
    assert s["parent"]["mean"] == 2
    assert panel.paired(events) == {
        "events": ["A", "D"],
        "means": {"clean": 1.5, "hindsight": 2},
        "lower": {"clean": 1, "hindsight": 0},
        "same_support": ["A"],
    }
    with pytest.raises(ValueError, match="Incomplete"):
        panel.summarize({"A": {"clean": v}})


def test_missing_receipt_cannot_be_created_by_scoring(tmp_path):
    p = tmp_path / "forecasts.json"
    with pytest.raises(FileNotFoundError):
        panel.ledger._record(p, {}, False)
    panel.ledger._record(p, {"curves": []}, True)
    with pytest.raises(ValueError, match="Unexpected receipt"):
        panel.ledger._record(p, {"curves": [1]}, False)


def test_replay_enforces_audit_and_no_fallback():
    trial = {"point": [0.0], "terms": [], "audit": {"failure": "numerics"}}
    saved = SimpleNamespace(audit=lambda *args: {"failure": "numerics"})
    assert panel.replay(None, saved, trial, {}) == {"failure": "numerics"}
    with pytest.raises(ValueError, match="qualification"):
        panel.replay(None, saved, trial | {"audit": {}}, {})
    with pytest.raises(ValueError, match="Assignment mismatch"):
        panel.issue(
            {"fold": {"omitted": "A"}},
            {"fold": ([{"trajectory_id": "A"}], None, None)},
            {},
            {},
            {"A": {}},
        )


def test_disqualified_illustrations_stay_out_of_summary():
    y = np.arange(3.0)
    c = {
        "failure": "mesh",
        "illustration_only": {"predicted": y.tolist(), "gap": 0.0, "review": False},
    }
    retry = panel.metrics(c, y, y, 2.0, 1.0)
    assert retry["illustration_only"]["nmse"] == 0
    assert not panel.qualified(retry)
    assert "nmse" not in retry
    events = {"A": dict.fromkeys(panel.ARMS, retry)}
    assert panel.summarize(events)["clean"]["mean"] is None
    assert panel.paired(events)["events"] == []


def test_objective_replayed_at_the_same_point(monkeypatch):
    trial = {"point": [0.0], "terms": [], "loss": 4.0}
    g = SimpleNamespace(grid=SimpleNamespace(w=np.ones(1)), y=np.array([1.0]))
    fake = SimpleNamespace(evaluate=lambda p: np.array([[p[0] + 3.0, 0.0]]))
    monkeypatch.setattr(panel.flow, "Flow", lambda *args: fake)
    assert panel.objective(g, trial) == 4.0
    with pytest.raises(ValueError, match="objective"):
        panel.objective(g, {**trial, "point": [1.0]})
