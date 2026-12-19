"""Exact lattice comparison, early termination and graph-search integration."""

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import causal_assess as audit
from scripts.graph_release import closure as cl
from scripts.graph_release.projection import Mixture
from scripts.graph_release.search import Edit, Problem, search
from scripts.graph_release.topology import Fact, Graph
from tests.test_graph_release_construct import records


def test_shortcuts_equal_exhaustive_and_budget_never_adds_false_constraints():
    rng = np.random.default_rng(31)
    for length in range(8):
        atoms = tuple(Fact(f"s{i}", "y") for i in range(length))
        for _ in range(12):
            costs = rng.normal(size=(length, 2)) ** 2

            def fixture(k, costs=costs, length=length):
                subset = costs[[bool(k >> i & 1) for i in range(length)]]
                return cl.Local(
                    subset[:, 0].sum() - costs[:, 0].sum() / 2,
                    subset[:, 1].sum() - costs[:, 1].sum(),
                )

            alpha = 0.1
            truth = [
                i
                for i in range(1 << length)
                if not fixture(i).exceeds(fixture(i), -np.log(alpha))
            ]
            exact = cl.solve(atoms, fixture, alpha=alpha)
            assert not exact.unresolved and exact.evaluated <= 1 << length
            for budget in (0, 1, 3, 7, 15):
                early = cl.solve(atoms, fixture, alpha=alpha, budget=budget)
                assert early.evaluated <= budget
                for k in range(1 << length):
                    assert exact.consistent(k) == any(k & t == k for t in truth)
                    if exact.consistent(k):
                        assert early.consistent(k)
            for k in range(1 << length):
                support = frozenset(atoms) - cl.decode(atoms, k)
                cut = exact.obstruction(support)
                if cut is not None:
                    assert cut.isdisjoint(support)
                    for f in cut:
                        mask = sum(
                            1 << i for i, x in enumerate(atoms) if x in cut - {f}
                        )
                        assert exact.consistent(mask)


def test_no_specific_input_is_identifiable_but_one_is_needed():
    rows = records(same=True)
    sd = {"y": 0.1}
    obs = audit._values([r["targets"] for r in rows], sd)
    law = Mixture(obs[None, :], np.zeros(1), np.ones(1))
    env = audit.EqualityEnvelope([inputs(r) for r in rows], sd)
    test = cl.test_graphs(env, law, obs)
    assert test.minimum_needed(frozenset(test.atoms)) >= 1
    assert not test.individual()
    clause = test.obstruction(frozenset())
    assert {q.source for q in clause} == {"u", "v"}
    options = tuple(
        Edit(x, Graph(edges=frozenset({(x, "y")}))) for x in ("u", "v", "w")
    )
    p = Problem(Graph(states=frozenset({"y"})), options, evidence=test)
    report = search(p, keep=2)
    assert [s.picked for s in report.solutions] == [(0,), (1,)]


def test_incompatible_even_with_all_dependencies_is_not_a_required_edge():
    empty = cl.solve((), lambda _: cl.Local(5.0, 0.0))
    assert empty.minimum_needed(frozenset()) is None
    assert empty.obstruction(frozenset()) == frozenset()
    assert not search(Problem(Graph(), (), evidence=empty)).solutions
    with pytest.raises(ValueError):
        empty.consistent(2)
    with pytest.raises(ValueError):
        cl.solve((), lambda _: None, budget=-1)
    with pytest.raises(ArithmeticError):
        cl.Local(float("nan"), 0.0)


def test_no_contrasts_leaves_every_path_unresolved():
    rows = records()
    for i, r in enumerate(rows):
        r["targets"]["y"][0] = i * 100.0
    env = audit.EqualityEnvelope([inputs(r) for r in rows], {"y": 0.2})
    obs = audit._values([r["targets"] for r in rows], {"y": 0.2})
    s = cl.test_graphs(env, Mixture(obs[None, :], np.zeros(1), np.ones(1)), obs)
    # Measured initial values can account for these differences without u or v.
    assert s.obstruction(frozenset({Fact("y", "y", "initial")})) is None
    assert not s.individual()
