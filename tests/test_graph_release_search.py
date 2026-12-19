"""Match exhaustive graph construction including mediated and multi-edit paths."""

from itertools import combinations
from random import Random

import numpy as np
import pytest

from scripts.graph_release.evidence import Screen
from scripts.graph_release.search import Edit, Problem, Solution, search
from scripts.graph_release.topology import Fact, Graph


def _brute(p: Problem, max_cost: int, accepted=lambda s: True) -> list[Solution]:
    return sorted(
        Solution(p.cost(s), s)
        for size in range(len(p.edits) + 1)
        for s in combinations(range(len(p.edits)), size)
        if p.cost(s) <= max_cost and p.eligible(p.graph(s)) and accepted(s)
    )


def _edit(i, u, v, states=(), extra=()):
    return Edit(
        str(i), Graph(frozenset(states), frozenset({(u, v)})), 1, frozenset(extra)
    )


def _problem():
    return Problem(
        Graph(),
        (
            _edit(0, "u", "x", ["x"], ["pool"]),
            _edit(1, "x", "y", ["x"], ["pool"]),
            _edit(2, "u", "y", ["y"]),
            _edit(3, "v", "x"),
            _edit(4, "z", "u"),
        ),
        (frozenset({Fact("u", "y", "delayed_path")}),),
        frozenset({Fact("z", "y")}),
    )


def test_delayed_path_with_no_direct_single_edit_and_supplements():
    p = _problem()
    k = search(p, keep=50)
    assert k.status == "exhausted"
    assert list(k.solutions) == _brute(p, 99)
    assert k.solutions[0] == Solution(3, (0, 1))
    assert k.solutions[-1] == Solution(5, (0, 1, 2, 3))
    assert search(p, budget=2).solutions == ()
    q = search(p, keep=2, nodes=1)
    assert not q.exact and q.frontier == 1
    assert search(p, accept=lambda s: 3 in s).solutions == (Solution(4, (0, 1, 3)),)
    with pytest.raises(ValueError):
        search(p, nodes=0)


def test_reject_empty_clauses_and_apply_a_weak_aggregate_cut():
    edits = (_edit(0, "u", "y"), _edit(1, "v", "y"))
    k = search(Problem(Graph(), edits, (frozenset(),)))
    assert not k.solutions and k.work["unreachable"] == 1 and k.exact
    cuts = tuple(frozenset({Fact(x, "y")}) for x in ("u", "v"))
    e = Screen(cuts, np.array([[0.12, 0.53], [0.08, 0.49]]), 2, 0.05)
    p = Problem(Graph(), edits, evidence=e)
    result = search(p, keep=4)
    assert result.solutions == (
        Solution(1, (0,)),
        Solution(1, (1,)),
        Solution(2, (0, 1)),
    )


def test_exhaustive_random_cycles_initialization_and_shared_costs():
    rng = Random(357)
    nodes = "uvxyz"
    for _ in range(110):

        def edit(i):
            edges = frozenset(
                (rng.choice(nodes), rng.choice("xyz")) for _ in range(rng.randrange(3))
            )
            initial = (
                frozenset([("a", rng.choice("zx"))])
                if rng.random() < 0.3
                else frozenset()
            )
            return Edit(
                str(i),
                Graph(
                    frozenset(rng.sample(list("xyz"), rng.randrange(3))), edges, initial
                ),
                rng.randrange(1, 4),
                frozenset({rng.choice("klm")}),
            )

        def clause():
            return frozenset(
                Fact(
                    rng.choice("auvxy"),
                    rng.choice("yx"),
                    rng.choice(["path", "memory", "delayed_path", "initial"]),
                )
                for _ in range(rng.randrange(1, 5))
            )

        p = Problem(
            edit(99).graph,
            tuple(edit(i) for i in range(6)),
            (clause(), clause()),
            clause(),
        )
        expected = _brute(p, 11)
        for pack in [False, True]:
            result = search(p, keep=4, budget=11, packing=pack)
            assert result.exact and list(result.solutions) == expected[:4]
        partial = search(p, keep=2, budget=11, nodes=2)
        if expected and not partial.exact:
            assert (
                min([partial.frontier] + [s.cost for s in partial.solutions])
                <= expected[0].cost
            )
