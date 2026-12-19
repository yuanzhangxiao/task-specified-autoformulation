"""The graph test only claims distinctions implied by controlled interventions."""

from copy import deepcopy
from math import log, sqrt

import numpy as np
import pytest
from scipy.special import expit, ndtr

from scripts.graph_release.contrasts import bounded, design, irredundant
from scripts.graph_release.evidence import (
    Forecast,
    Screen,
    log_components,
    posterior,
    power_floor,
    screen,
)
from scripts.graph_release.topology import Fact
from tests.test_history_certificate import _row


def _events():
    return [_row(0, [0, 0, 0, 0], [0, 0, 0, 0]), _row(1, [0, 1, 0, 0], [0, 0, 2, 5])]


def test_disjunction_does_not_invent_a_required_single_source():
    r = _events()
    for i, e in enumerate(r):
        e["auxiliaries"] = {"v": [0, i, i, i]}
    (w,) = bounded(r, {"y": 1.0})
    assert w.clause == {Fact("u", "y", "memory"), Fact("v", "y")}
    assert w.index == 3 and w.report()["minimum_worst_error"] == 2.5
    assert not bounded(r, {"y": 2.5})
    assert bounded(r, {"y": np.nextafter(2.5, 0.0)})
    a, _ = sorted(w.clause)
    assert irredundant([w.clause, frozenset({a})]) == (frozenset({a}),)
    r[1]["targets"]["y"][0] = 1
    assert Fact("y", "y", "initial") in bounded(r, {"y": 0})[0].clause
    r[1]["time"][2] = 2.1
    assert not design(r)


def test_current_and_historical_differences_and_witness_of_no_solution():
    r = _events()
    r[1]["targets"]["y"][1] = 8
    c = bounded(r, {"y": 0.1})
    assert {next(iter(w.clause)).kind for w in c} == {"path", "memory"}
    r[1]["inputs"] = deepcopy(r[0]["inputs"])
    assert bounded(r, {"y": 1.0})[0].clause == set()
    assert screen(r, {"y": 0.05}).obstruction(frozenset()) == set()
    r[1]["trajectory_id"] = "val_001"
    with pytest.raises(ValueError, match="train"):
        bounded(r, {"y": 1.0})


def test_design_does_not_use_post_start_outcomes():
    r = _events()
    before = design(r)
    r[1]["targets"]["y"][1:] = [97] * 3
    assert design(r) == before
    r[1]["covariates"]["c"] = 1.0
    r[0]["covariates"]["c"] = 2.0
    assert all(
        {Fact("c", "y"), Fact("c", "y", "initial")} <= c.clause for c in design(r)
    )


def test_sum_synchronized_before_max_and_overlap_cannot_be_multiplied():
    u, v = frozenset({Fact("u", "y")}), frozenset({Fact("v", "y")})
    s = Screen((u, v), np.array([[0.0, 0.6, 0.1], [0.0, 0.1, 0.6]]), 2, 0.05)
    assert s.obstruction(frozenset()) is None
    s = Screen((u, v), np.array([[0.0, 0.6, 0.1], [0.0, 0.5, 0.6]]), 2, 0.05)
    assert s.obstruction(frozenset()) == u | v and not s.individual()
    assert s.obstruction(u) is None and s.obstruction(v) is None
    assert screen(_events(), {"y": 0.1}).individual() == (
        frozenset({Fact("u", "y", "memory")}),
    )


def test_posterior_is_not_the_product_of_pair_factors():
    r = _events()

    def null(events):
        assert all("targets" not in e for e in events)
        return [{"y": [0] * 4} for _ in events]

    f = Forecast.issue("null", (), (), null, r, 2.0)
    g = Forecast(
        "rival",
        frozenset(),
        frozenset({Fact("u", "y", "memory"), Fact("u", "y")}),
        tuple(e["targets"] for e in r),
    )
    p = posterior(r, (f, g), {"y": 2.0})
    np.testing.assert_allclose(p[1], expit(np.array([0, 0, 4, 29]) / 8 - log(2)))
    # The sole responsive contrast uses variance 2 sigma^2.
    s = screen(r, {"y": 2.0}, bank=(g,), robust=False)
    assert s.trajectory(f.support)[-1] == pytest.approx(0.025 * (1 + np.exp(29 / 16)))
    assert not s.trajectory(g.support).any()
    bad = Forecast.issue("leak", ["train_1"], (), null, r)
    with pytest.raises(ValueError, match="overlap"):
        screen(r, {"y": 1.0}, bank=(bad,))
    with pytest.raises(ValueError, match="scales"):
        posterior(r, (f, g), {"y": 0.0})


def test_probability_bound_under_bias_and_power_at_known_signal():
    f = np.ones((1, 8))
    v = log_components(np.ones(8), 0.5, f, np.array([0.0]), robust=False)
    assert np.allclose(v, 0.0)
    assert power_floor(f[0], f[0], bias=0, alpha=0.05, weight=1) == pytest.approx(
        ndtr((4 + log(0.05)) / sqrt(8))
    )
    assert power_floor(f[0], f[0], bias=0.5, alpha=0.05, weight=1) < 0.2
    with pytest.raises(ValueError, match="Invalid"):
        power_floor(f[0], f[0], bias=0.5, alpha=0.05, weight=2)
