"""Distributional and algorithmic checks independent of the fitting routine."""

from itertools import combinations, product

import numpy as np
import pytest
from scipy.special import logsumexp

from scripts.graph_release import invariant as inv
from scripts.graph_release import projection as pr
from scripts.graph_release.topology import Fact


def law(x):
    a = np.atleast_2d(np.array(x, float))
    return pr.Mixture(a, np.zeros(len(a)), np.ones(len(a)))


def test_identical_high_readings_cannot_challenge_any_ban():
    y = np.full(12, 10000.000000000004 / 1e-12)
    g = np.tile([0, 1], 6)
    data = inv.center(y, pr.Projection.build(g))
    assert not data.any()
    np.testing.assert_equal(inv.marginal(law([y]), g, y), [0.0])
    np.testing.assert_equal(inv.marginal(law([y]), np.arange(12), y), [0.0])


def test_marginal_direct_density_and_dominance_under_shifts():
    rng = np.random.default_rng(18)
    m = rng.normal(size=(5, 9))
    y = rng.normal(size=(23, 9))
    mix = pr.Mixture(m, np.arange(5), np.array([1.0, 1.0, 2.0, 4.0, 8.0]))
    labels = np.repeat([0, 1, 2], 3)
    a = inv.marginal(mix, labels, y)
    p = pr.score(mix, pr.Projection.build(labels), y)
    assert np.all(a >= p.profile - 1e-12)
    r = np.eye(9) - np.kron(np.eye(3), np.ones((3, 3)) / 3)
    direct = logsumexp(
        mix.log_weights
        - 6 * np.log(mix.sd)
        - 0.5 * np.sum((((y[:, None] - m) @ r) / mix.sd[None, :, None]) ** 2, axis=2),
        axis=1,
    ) + 0.5 * np.sum((y @ r) ** 2, axis=1)
    np.testing.assert_allclose(a, direct, atol=1e-12)
    np.testing.assert_allclose(
        a, inv.marginal(mix, labels, y + np.repeat([10, -3, 7], 3)), atol=1e-12
    )


def test_exact_capped_match_against_independent_exhaustion():
    rng = np.random.default_rng(4)
    for n in range(2, 9):
        weights = {pair: float(rng.uniform()) for pair in combinations(range(n), 2)}
        for k in range(4):
            chosen = inv.matching(n, weights, k)
            best = max(
                sum(weights[e] for e in comb)
                for r in range(k + 1)
                for comb in combinations(weights, r)
                if len({a for edge in comb for a in edge}) == 2 * r
            )
            assert np.isclose(sum(weights[e] for e in chosen), best)
            greedy = inv.matching(18, weights, k)
            assert 2 * sum(weights[e] for e in greedy) >= best
            assert greedy == inv.matching(18, dict(reversed(list(weights.items()))), k)
    with pytest.raises(ValueError):
        inv.matching(2, {(1, 1): 1})
    with pytest.raises(ValueError):
        inv.matching(2, {(0, 1): np.inf})


def design(n=12):
    return [{"time": [0.0, 1.0, 2.0], "initial": {"y": 0.0}} for _ in range(n)]


def test_finite_orbit_validity_with_dependencies_and_ties():
    # Two measurements in each whole-event contrast move in opposite directions.
    m = np.tile([1.0, -2.0, -1.0, 2.0], 6)
    g = np.repeat(np.arange(6), 4)
    plan = inv.pair_plan(design(), law(m), g)
    assert plan.minimum_p == 1 / 64 and len(plan.edges) == 6
    signs = np.array(list(product((1.0, -1.0), repeat=6)))
    y = np.repeat(signs, 4, axis=1) * m
    p = inv.signs(plan, y)
    assert sum(p.p <= 0.025) == 1 and p.p[0] == 1 / 64
    assert np.mean(np.exp(p.log_e)) == pytest.approx(1.0)
    np.testing.assert_equal(inv.signs(plan, y + np.tile([9.0, 2.0], 12)).p, p.p)
    sym = inv.pair_plan(design(), law([m, -m]), g)
    assert inv.signs(sym, y).p.min() == 2 / 64
    null = inv.pair_plan(design(), law(m), np.arange(24))
    assert inv.signs(null, y).p.min() == 1.0
    with pytest.raises(ValueError, match="design"):
        inv.pair_plan([r | {"targets": {}} for r in design()], law(m), g)


def test_ragged_grids_multiple_targets_and_changing_coordinate_set():
    d = design(3)
    d[2]["time"] = [0.0, 1.0]
    d = [e | {"initial": {"a": 0.0, "y": 0.0}} for e in d]
    g = np.arange(10)
    g[2] = 0
    g[8] = 6
    plan = inv.pair_plan(d, law(np.arange(10)), g)
    assert len(plan.edges) == 1
    edge = plan.edges[0]
    assert edge.events == (0, 1)
    np.testing.assert_equal(edge.left, [0, 6])
    np.testing.assert_equal(edge.right, [2, 8])
    for cap in [-1, 11]:
        with pytest.raises(ValueError):
            inv.pair_plan(d, law(np.arange(10)), g, cap=cap)


def test_closure_is_conservative_even_with_nonmonotone_scores_and_interruptions():
    rng = np.random.default_rng(18)
    for n in range(8):
        atoms = tuple(Fact(str(i), "y") for i in range(n))
        for _ in range(10):
            raw = rng.uniform(size=1 << n) > 0.2
            reference = [
                any(i & j == i and not r for j, r in enumerate(raw))
                for i in range(len(raw))
            ]
            for budget in [0, 2, 7, len(raw)]:
                result = inv.traverse(atoms, raw.__getitem__, budget=budget)
                assert result.evaluated <= budget
                for k, a in enumerate(reference):
                    if a or not result.unresolved:
                        assert result.consistent(k) == a
    with pytest.raises(ValueError):
        inv.traverse(atoms, lambda _: True, budget=-1)
