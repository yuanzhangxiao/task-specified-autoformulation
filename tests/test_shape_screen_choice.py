"""Selection should use whole events and never prefer a tie over simplicity."""

import numpy as np
import pytest

from scripts.shape_screen.choice import RIDGE, Panel, decide


def test_blocks_agree_with_direct_training_subsets():
    rng = np.random.default_rng(1201)
    sizes = (3, 5, 2, 7, 3)
    n = sum(sizes)
    r, x = rng.normal(size=n), rng.normal(size=(n, 6))
    x[:, 4] = x[:, 1]
    x[:, 5] = 0
    x[:3, 5] = 100.0
    panel = Panel(r, sizes, x[:, :2])
    result = panel.scores(x[:, 2:])
    for i, (lo, hi) in enumerate(zip(panel.bounds[:-1], panel.bounds[1:], strict=True)):
        train = (np.arange(n) < lo) | (np.arange(n) >= hi)
        keep = np.linalg.norm(x[train], axis=0) > 0
        a = x[train][:, keep]
        penalty = np.sqrt(RIDGE) * np.diag(np.linalg.norm(a, axis=0))
        theta = np.linalg.lstsq(
            np.vstack((a, penalty)), np.r_[r[train], np.zeros(keep.sum())], rcond=None
        )[0]
        assert result[i] == pytest.approx(
            np.sum((r[~train] - x[~train][:, keep] @ theta) ** 2)
        )


@pytest.mark.parametrize("which", ["keep", "refit", "starter", "ask"])
def test_all_four_actions_and_invariance_to_units(which):
    a, b, c = np.tile(np.eye(3), (6, 1)).T
    r = {"keep": np.zeros_like(a), "refit": a, "starter": b, "ask": c}[which]
    q = Panel(r, (3,) * 6, a[:, None])
    for scale in (1e-4, 1, -1e5):
        score = q.site((scale * b)[:, None], c[:, None])
        result = decide(q.base(), {"A": score, "B": score})
        assert result["action"] == which
        expected = ["A", "B"] if which in ("ask", "starter") else []
        assert result["locations"] == expected


def test_distinct_location_for_more_flexible_edit_and_one_exception():
    base = {"keep": [1.0] * 5, "refit": [0.9] * 5}
    sites = {
        "hidden": {"starter": [0.85] * 5, "ask": [0.2] * 5},
        "output": {"starter": [0.6] * 5, "ask": [0.5] * 5},
    }
    assert decide(base, sites)["locations"] == ["hidden"]
    for value in sites.values():
        value["ask"] = [0.0, 0.6, 0.6, 0.6, 0.6]
    assert decide(base, sites)["action"] == "starter"
    assert decide(base, sites, 10)["action"] == "keep"


def test_incomplete_data_and_invalid_scores():
    with pytest.raises(ValueError):
        Panel(np.ones(3), (1, 2), np.ones((3, 2)))
    with pytest.raises(ValueError):
        decide({"keep": [3.0] * 3, "refit": [0.0, np.nan, 1.0]}, {})
    with pytest.raises(ValueError):
        decide({"keep": [2.0] * 4}, {})
    x = np.arange(4.0)
    a = Panel(x, (1, 1, 2), np.zeros((4, 0)))
    assert np.allclose(a.scores(np.zeros((4, 1))), x[[0, 1, 3]] ** 2 + [0, 0, 4])
    with pytest.raises(ValueError):
        a.scores(np.full((4, 1), np.inf))
