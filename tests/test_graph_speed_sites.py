"""The graph edit preserves directions and can avoid redundant fits."""

import numpy as np
import pytest

from scripts.graph_speed import sites


def test_strong_components_existing_edges_only():
    d = np.array([[1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1], [0, 0, 1, 1]])
    choices = sites.families(d, [2, 0, 1])
    assert len(choices) == 8
    assert {s.driver for s in choices if s.members == (1, 2)} == {0, 1, 2}
    assert sites.families(d, []) == []
    with pytest.raises(ValueError):
        sites.families(d, [0, 0])
    for s in choices:
        for a in [-0.75, 0.0, 0.75]:
            f = np.array([1.0, -1.0, 2.0, 0.0])
            q = sites.change([0.1, 3.0, -52.0, 100.0], f, [s], [a], np.sqrt)
            assert np.all(np.sign(q) == np.sign(f))
            assert q[3] == 0 and q[2] == -2 * q[1]
            np.testing.assert_allclose(
                sites.change(np.zeros(4), f, [s], [a], np.sqrt), f
            )


def test_projection_agrees_with_joint_linear_solution():
    rng = np.random.default_rng(73)
    j = rng.normal(size=(50, 3))
    s = rng.normal(size=(50, 5))
    r = 3 * rng.normal(size=50)
    o = sites.screen(r, j, s)
    assert o["rank"] == 3
    for i, v in enumerate(s.T):
        full = np.linalg.lstsq(np.column_stack([j, v]), -r, rcond=None)[0]
        a = np.clip(full[-1], -sites.LIMIT, sites.LIMIT)
        u = r + a * v
        b = np.linalg.lstsq(j, -u, rcond=None)[0]
        assert np.linalg.norm(u + j @ b) ** 2 == pytest.approx(
            o["after_refit"] - o["profile"][i]
        )


def test_rank_deficient_duplicate_and_zero():
    j = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    v = np.array([[10.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    outcome = sites.screen([10.0, 1.0, 0.0], j, v)
    assert outcome["rank"] == 1
    assert outcome["choices"] == {"raw": 0, "profile": 1}
    assert outcome["profile"][0] == 0.0
    assert outcome["profile_step"][1] == -0.75
    assert sites.screen([0.0, 0.0, 0.0], j, v)["choices"]["profile"] is None
    assert sites.screen([1.0, 0.0, 0.0], j, v)["choices"]["profile"] is None
    assert sites.screen([1.0, 0.0, 0.0], np.zeros_like(j), v)["choices"]["profile"] == 0
    with pytest.raises(ValueError):
        sites.screen([np.inf], j, v)
