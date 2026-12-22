"""Numerical ranking on unlabelled, synthetic signals with known missing paths."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.feature_revision import rank
from scripts.protected_rehearsal import shapes
from tests.test_protected_rehearsal_nominate import example


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_known_dependency_and_exclusions(kind):
    study, grid, proof, base, _ = example(kind)
    answer = rank.screen(study, proof, grid, base)
    assert answer["cost"]["jacobian"] == 1 and answer["directions"] > 0
    option = answer["groups"][0]
    assert option["route"]["route"]["kind"] == kind
    assert option["route"]["route"]["driver"] == "b"
    assert option["route"]["route"]["port"] == 0
    assert option["term"]["term"]["operation"] == "T"
    assert option["coords"] == [0]
    proof["contract"]["excluded"] = [["b", "height", "path"]]
    changed = rank.screen(study, proof, grid, base)
    assert "Failed public graph audit" in changed["excluded"]
    assert all(
        q.get("route", {}).get("route", {}).get("driver") != "b"
        for q in changed["groups"]
    )


def test_ranking_skips_no_work_and_can_use_a_parameter_only_fallback(monkeypatch):
    s, g, p, b, _ = example()
    ready = b | {"review": {"report": {"shapes": []}}}
    assert rank.screen(s, p, g, ready)["cost"]["forward"] == 0

    def broken(*args):
        raise ArithmeticError

    monkeypatch.setattr(rank, "_directions", broken)
    result = rank.screen(s, p, g, b)
    assert result["diagnostic"] == "screen_unresolved"
    assert result["groups"][0]["coords"] == [0]


def test_projected_candidate_with_no_extra_effect_is_discarded():
    signals = np.array([[1, 1, 1, 0], [2, 0, 0, 1]], float)
    sites = [{"term": {"port": 0}}, {"term": {"port": 1}}]
    chosen = rank._rank(signals.T @ signals, [4], sites, 1)
    assert chosen["coords"] == [4]
    assert chosen["term"]["term"]["port"] == 1
    assert chosen["term"]["score"] == pytest.approx(1)
    assert chosen["term"]["linear_gain"] == pytest.approx(2)
    assert rank._offer(sites[0], 0, 1) is None


@pytest.mark.parametrize("polarity", [-1, 1])
def test_missing_turn_probes_use_both_sides_on_irregular_grids(polarity):
    t = np.geomspace(1.0, 5.0, 71)
    i = np.arange(len(t))
    obs = polarity * np.interp(i, [0, 15, 28, 50, 70], [1, 4, 2, 7, 1])
    pred = polarity * np.interp(i, [0, 40, 70], [1, 7, 1])
    label = "high" if polarity > 0 else "low"
    tests = shapes.trace(t, obs, pred, 1.0)
    tag = label + "_turn2"
    assert tests[tag]["predicted"] is None
    task = SimpleNamespace(rows=[{"time": t}], observations=[obs[:, None]], sd=[1.0])
    columns = np.stack([obs - pred, obs - pred], axis=1)[:, None, :]
    group = {"output": 0, "focus": [{"row": 0, "output": 0, "key": tag}]}
    blocks = rank._moments(task, group, columns, pred[:, None])
    assert blocks.shape == (11, 2)
    np.testing.assert_allclose(blocks[:2, 0], blocks[:2, 1], atol=1e-12)
    assert np.isfinite(blocks).all()


def test_rank_uses_forecast_extreme_versus_measured_maximum():
    t = np.arange(7)
    obs = np.array([1, 3, 7, 5, 3, 2, 0.0])
    pred = np.array([1, 2, 3, 4, 9, 3, 0.0])
    task = SimpleNamespace(rows=[{"time": t}], observations=[obs[:, None]], sd=[1.0])
    columns = np.stack([obs - pred, t], axis=1)[:, None, :]
    group = {"output": 0, "focus": [{"row": 0, "output": 0, "key": "high_extreme"}]}
    row = rank._moments(task, group, columns, pred[:, None])
    assert row[0, 0] / row[0, 1] == pytest.approx((7 - 9) / 4)
