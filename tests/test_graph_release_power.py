"""Detectability allocation must work independently of response values."""

from itertools import combinations, product
from math import log

import numpy as np
import pytest
from scipy.special import ndtr

from scripts.graph_release import power as p
from tests.test_graph_release_invariant import law


def test_minimum_signs_and_exhaustive_matching():
    assert [p.needed(x) for x in [0.5, 0.1, 0.025, 0.015625]] == [1, 4, 6, 6]
    with pytest.raises(ValueError):
        p.needed(1.0)
    rng = np.random.default_rng(5)
    for n in range(4, 9):
        pairs = [
            p.Edge(
                e, np.array([0]), np.array([1]), np.ones(1), np.log(rng.uniform(size=3))
            )
            for e in combinations(range(n), 2)
        ]
        pi = np.array([0.25, 0.3, 0.45])
        chosen = p.optimize(n, 2, pairs, np.log(pi), n // 2)
        assert chosen.exact and chosen.log_lower <= chosen.log_working_power + 1e-13
        ref = max(
            pi @ np.sum([t.log_success for t in ix], axis=0)
            for ix in combinations(pairs, n // 2)
            if len({i for t in ix for i in t.events}) == n // 2 * 2
        )
        assert ref == pytest.approx(chosen.log_lower)
    with pytest.raises(ValueError):
        p.optimize(n, 2, pairs + pairs, np.log(pi), 2)


def _design(q):
    return [
        {
            "time": [0.0, 1.0],
            "inputs": {"x": [0.0, v]},
            "initial": {"y": 0.0},
            "covariates": {},
            "auxiliaries": {},
        }
        for v in q
    ]


def test_cardinality_before_separation_and_finite_orbit_level():
    x = np.repeat([-2.0, 0.0, 2.0], 4)
    d = _design(x)
    env = p.causal_assess.EqualityEnvelope(d, {"y": 1.0})
    g = np.zeros(len(x), int)
    high = p.invariant.pair_plan(d, law(x), g)
    assert len(high.edges) == 4 and high.minimum_p > 0.025
    outcome = p.prepare(d, env, law(x), g, 0.025)
    assert len(outcome.pairs) == 6
    assert outcome.log_lower == pytest.approx(outcome.log_working_power)
    assert p.p_values(outcome, x)[0] == 1 / 64
    y = np.tile(x, (64, 1))
    for row, signs in zip(y, product([1, -1], repeat=6), strict=True):
        for t, s in zip(outcome.pairs, signs, strict=True):
            row[list(t.events)] *= s
    assert sum(p.p_values(outcome, y) <= 0.025) == 1
    assert p.p_values(outcome, np.zeros(12))[0] == 1.0
    result, logs = p.assess(d, env, law(x), x)
    assert result.individual() and any(v["local_rejection"] for v in logs.values())
    empty = p.prepare(d, env, law([x, -x]), g, 0.025)
    assert not empty.pairs
    assert p.p_values(empty, x)[0] == 1.0


def test_working_power_matches_sampling_under_its_assumptions():
    x = np.tile([-1.0, 1.0], 6)
    d = _design(x)
    env = p.causal_assess.EqualityEnvelope(d, {"y": 1.0})
    plan = p.prepare(d, env, law(x), np.zeros(12, int), 0.025)
    assert plan.log_lower == pytest.approx(6 * log(ndtr(np.sqrt(2.0))))
    draws = np.random.default_rng(15).normal(x, 1, (30000, 12))
    assert (
        abs(np.mean(p.p_values(plan, draws) <= 0.025) - np.exp(plan.log_lower)) < 0.01
    )
    with pytest.raises(ValueError):
        p.assess(d, env, law(x), draws)
    assert not p.prepare(d, env, law(x), np.zeros(12, int), 0.001).pairs
