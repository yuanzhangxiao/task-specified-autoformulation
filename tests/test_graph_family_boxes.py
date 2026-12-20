"""Relax signed effect sizes without modifying the dynamics, rates or latent bounds."""

import numpy as np
import pytest

from scripts.graph_family import boxes, edits, optimize
from scripts.orion_cycles.search import initial
from scripts.orion_feedback.data import Event


def test_expand_only_eligible_coordinates():
    lo, hi = edits.bounds(())
    p = (hi + lo) / 2
    p[[8, 10, 11, 18]] = hi[[8, 10, 11, 18]]
    p[20] = lo[20]
    assert list(boxes.faces(p, lo, hi, "face")) == [8, 20]
    assert not {0, 1, 2, 3, 9, 10, 11, 13, 14, 18}.intersection(
        boxes.faces(p, lo, hi, "all_signed")
    )
    p[0] = -1
    with pytest.raises(ValueError):
        boxes.faces(p, lo, hi, "face")


def test_refinement_respects_locked_rate_and_boundaries():
    pytest.importorskip("casadi")
    t = np.linspace(0, 8, 81)
    panel = optimize.Panel([Event(t, np.sin(t), np.cos(t))])
    point = initial(False, 1, None)
    lo, hi = edits.bounds(())
    lo[20] *= 2
    hi[20] *= 2
    r = boxes.solve(panel, point, True, lo, hi, 3)
    assert 0 < r["calls"] <= 3
    assert r["point"][1] == point[1]
    assert np.all((r["point"] >= lo) & (r["point"] <= hi))
    with pytest.raises(ValueError):
        boxes.solve(panel, point, True, lo, hi, 0)
