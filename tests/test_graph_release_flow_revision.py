"""Conditional ranking formula matches direct local optimization."""

import numpy as np
import pytest

from scripts.graph_release import flow_revision as revision
from scripts.graph_release.search import Problem
from scripts.graph_release.topology import Fact, Graph
from tests.test_graph_release_flow_solve import setup


def test_projected_gain_matches_joint_solve_with_collinearity():
    rng = np.random.default_rng(605)
    y = rng.normal(size=30)
    x = rng.normal(size=(30, 4))
    z = np.column_stack((x[:, 1], rng.normal(size=(30, 13))))
    before, gains = revision.incremental(x, y, z)
    assert gains[0] == 0.0
    for j in range(z.shape[1]):
        xx = np.column_stack((x, z[:, j]))
        d = y - xx @ np.linalg.lstsq(xx, y, rcond=None)[0]
        assert before - gains[j] == pytest.approx(d @ d)
    assert revision.incremental(np.column_stack((x, x[:, 1])), y, z) is None


def test_every_revision_keeps_paths_and_changes_the_graph():
    m, _, _, rows = setup()
    p = Problem(Graph(), (), tuple(frozenset({Fact(u, "y")}) for u in ("u", "v")))
    trial = {"model": m, "audit": {"targets": {"y": {"mean": 0.1}}}}
    suggestions = revision.revisions([trial], p, rows)
    assert suggestions
    assert all(
        p.eligible(revision.flow_search.graph(s["equations"])) for s in suggestions
    )
    assert all(revision.signature(m) != revision.signature(s) for s in suggestions)
