"""Check eligibility of both matched controls and non-increasing promotion."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.graph_family import edits, flow, optimize, search
from scripts.orion_cycles import search as parent
from scripts.orion_feedback.data import Event

pytest.importorskip("casadi")


def events():
    t = np.linspace(0.0, 4.0, 33)
    return [Event(t, np.sin(t * i), np.cos(t)) for i in [1.0, 2.5]]


def test_refit_budget_and_decay_protection():
    d = events()
    grid = flow.Inputs(d)
    pp = parent.initial(False, 1, 0.42)
    active = ("speed/v", "activation/M", "storage/Q")
    p = np.r_[pp, 0.13, 0.5, -0.4]
    y = flow.Flow(grid, active).evaluate(p)[:, 0]
    first = optimize.refine(grid, y, active, p, True, cap=5)
    assert not first["bad"] and first["loss"] < 1e-20
    panel = optimize.Panel(d)
    for slot in range(2):
        start = optimize.start(pp, True, slot)
        trial = panel.fit((), start, True, cap=4)
        assert trial["point"][1] == 0.42 and start[1] == 0.42
        assert 0 < trial["calls"] <= 4
        assert "training_nmse" in trial["audit"]
    with pytest.raises(ValueError):
        optimize.refine(grid, y, active, p, True, cap=0)


def test_early_expansion_and_common_pool():
    assert search.offered("staged", 2, set(), 1)[0] == 2
    tier, pool = search.offered("staged", 0, set(), 0)
    assert tier == 1 and len(pool) == 10
    tier2, change = search.offered("staged", 1, set(pool), 1)
    assert tier2 == 2 and len(change) == 44
    assert search.offered("staged", 4, set(), 1) == search.offered("broad", 0, set(), 0)
    assert len(edits.MENU) == 144


def test_unchanged_decision_and_broken_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "ROUNDS", 1)
    monkeypatch.setattr(search, "identity", lambda: {"local": 1})
    d = events()
    base = parent.initial(False, 1, 0.5)
    # Use the same trajectory, independent integration grids.
    for row in d:
        row.y[1:] = flow.Flow(flow.Inputs([row], 4), ()).evaluate(base)[:, 0]
    model = {
        "artifact_sha256": "abc",
        "input": "q",
        "target": "w",
        "orientation": [1, 1],
        "scales": {},
    }
    monkeypatch.setattr(optimize, "basis", lambda *a: (d, True, base))
    answer = search.fit(tmp_path, "source", [], model, "refit")
    assert answer["choice"]["selected"]["id"] == "initial"
    assert answer["choice"]["counts"]["attempted"] == 2
    assert search.fit(tmp_path, "source", [], model, "refit") == answer
    with pytest.raises(ValueError):
        search.fit(tmp_path, "source", [], model, "staged")
    (tmp_path / "initial.json").write_text("{}")
    with pytest.raises((ValueError, KeyError)):
        search.fit(tmp_path, "source", [], model, "refit")
