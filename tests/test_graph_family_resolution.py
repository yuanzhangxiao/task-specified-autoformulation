"""Qualified recovery raises mesh accuracy while leaving admission criteria alone."""

import numpy as np
import pytest

from scripts.graph_family import edits, optimize, resolution
from scripts.orion_cycles.search import initial
from scripts.orion_feedback.data import Event


def test_recheck_only_numerical_failures(monkeypatch):
    audit = resolution.Audit([])
    p = initial(False, 1, None)
    fail = {"failure": "pathway", "grid_difference": 1e-7}
    accept = {"training_nmse": 0.3, "grid_difference": 1e-6}
    monkeypatch.setattr(audit, "probe", lambda *a: accept)
    path = audit.check((), p, fail)
    assert path["audit"] == fail and len(path["checks"]) == 1
    fixed = audit.check((), p, {"failure": "gap", "grid_difference": 0.01})
    assert fixed["factor"] == 4 and fixed["audit"] == accept
    monkeypatch.setattr(audit, "probe", lambda *a: {"failure": "limit"})
    exhausted = audit.check((), p)
    assert "failure" in exhausted["audit"] and exhausted["factor"] == max(
        resolution.LEVELS
    )


def test_same_initial_mesh_and_changed_grid():
    pytest.importorskip("casadi")
    t = np.linspace(0, 4, 41)
    data = [Event(t, np.sin(t), np.cos(t))]
    p = initial(False, 1, None)
    assert len(p) == edits.N
    old = optimize.Panel(data).audit((), p)
    assert resolution.Panel(data, 2).audit((), p) == old
    assert resolution.check_curve(data[0], (), p, 4) < 1e-5
    with pytest.raises(ValueError):
        resolution.Panel(data, 1)
