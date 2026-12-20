"""An intervention can suggest a new direction, but only full fitting can accept it."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.graph_family import exploration, flow, optimize, search
from scripts.orion_cycles import search as parent
from scripts.orion_feedback.data import Event

pytest.importorskip("casadi")


def test_pair_from_all_training_uses_full_fit_and_resumes(tmp_path, monkeypatch):
    t = np.linspace(0.0, 4.0, 33)
    data = [Event(t, np.sin(t * i), np.cos(t)) for i in (1.0, 2.5, 5.0)]
    base = parent.initial(False, 1, 0.5)
    for row in data:
        row.y[1:] = flow.Flow(flow.Inputs([row], 4), ()).evaluate(base)[:, 0]
    monkeypatch.setattr(search, "ROUNDS", 1)
    monkeypatch.setattr(optimize, "basis", lambda rows, info: (rows, True, base))
    original = optimize.Panel.fit
    seen = []

    def track(self, support, point, locked):
        assert self.grid.lengths == [32, 32, 32]
        assert locked and point[-1] == 0 and np.allclose(point[:-1], base)
        seen.append(support[-1])
        return original(self, support, point, locked, cap=2)

    monkeypatch.setattr(optimize.Panel, "fit", track)
    report = exploration.revise(tmp_path / "work", "first", data, {})
    assert len(set(seen)) == 2
    assert report["records"][0]["chosen"] == seen
    assert report["records"][0]["extra_screened"] == 432
    assert (
        report["selected"]["audit"]["training_nmse"]
        <= report["initial"]["training_nmse"]
    )
    assert exploration.revise(tmp_path / "work", "first", data, {}) == report
    assert len(seen) == 2
    with pytest.raises(ValueError, match="plan"):
        exploration.revise(tmp_path / "work", "different", data, {})


def test_invalid_second_proposal_does_not_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(optimize, "basis", lambda *a: ([], False, np.zeros(22)))

    class Panel:
        y = grid = None

        def __init__(self, d):
            pass

        def audit(self, *a):
            return {"training_nmse": 10.0}

        def fit(self, *a):
            pytest.fail("No refit allowed")

    monkeypatch.setattr(optimize, "Panel", Panel)
    monkeypatch.setattr(
        exploration.alternatives, "choose", lambda *a: {"chosen": ["a", "a"]}
    )
    with pytest.raises(ValueError, match="competing"):
        exploration.revise(tmp_path, "p", [], {})
