"""Independent checks on exact finite-library projection restrictions."""

from fractions import Fraction as F
from itertools import combinations

import numpy as np
import pytest

from scripts.graph_release import minimax, search, span
from scripts.graph_release.topology import Fact, Graph


def _matrix(x, y, b=0.0, starts=None):
    a = np.array(x, dtype=float)
    if starts is None:
        starts = np.zeros(len(y))
    return minimax.Matrix(a, np.array(y, dtype=float), np.array(starts, dtype=float), b)


def _least_error(data, keep):
    """Project by exact modified Gram-Schmidt, with no normal equations."""
    v = [data.delta(i) for i in range(len(data.measured))]
    unit = []

    def dot(x, y):
        return sum(a * b for a, b in zip(x, y, strict=True))

    def remove(y, x):
        c = dot(y, x) / dot(x, x)
        return [u - c * w for u, w in zip(y, x, strict=True)]

    for j in keep:
        x = list(map(F, data.columns[:, j]))
        for u in unit:
            x = remove(x, u)
        if any(x):
            unit.append(x)
            v = remove(v, x)
    return dot(v, v)


def _graph(m):
    return search.Problem(
        Graph(),
        tuple(
            search.Edit(str(j), Graph(edges=frozenset({(str(j), "y")})))
            for j in range(m)
        ),
    )


def test_every_projection_reduced_independently():
    rng = np.random.default_rng(115)
    for _ in range(35):
        nr, nc = rng.integers(1, 9, 2)
        x = rng.integers(-5, 6, (nr, nc)).astype(float)
        if nc > 2:
            x[:, 1] = x[:, 0] + x[:, -1]
        if nr % 2:
            x[:, 0] = 0
        data = _matrix(x, rng.normal(size=nr), 0.25, rng.normal(size=nr))
        q = span.project(data)
        assert q.squared_error == _least_error(data, range(nc))
        for ids, err in q.deletions:
            assert err == _least_error(data, sorted(set(range(nc)) - set(ids)))
        for length in range(min(nc, 3) + 1):
            for s in combinations(range(nc), length):
                if _least_error(data, s) <= q.threshold:
                    assert all(set(cut).intersection(s) for cut in q.required)


def test_alias_is_a_disjunction_and_graph_decides_which_term():
    a = _matrix([[0, 0, 0], [1, 2, 0], [0, 0, 1]], [0, 2, 1])
    assert span.project(a).required == ((0, 1), (2,))
    g = _graph(3)
    p = search.Problem(g.base, g.edits, forbidden=frozenset({Fact("0", "y")}))
    found, status = span.solve(p, a, max_terms=2, limit=2, nodes=20, attempts=1)
    assert status["status"] == "minimum_cost"
    assert (1, 2) in found and status["work"]["fits"] == 1


def test_strict_threshold_and_binary_differences():
    # Forming the difference in float first would erase this violation.
    d = _matrix([[], []], [1.0, 1.0], 1.0, [-(2.0**-70), 0])
    assert span.project(d).required == ((),)
    assert span.project(_matrix([[0.0], [0.0]], [1.0, -1.0], 1.0)).required == ()
    a = _matrix([[1.0], [0.0]], [1.0, 3.0], 1.0)
    assert span.project(a).required == ((),)
    found, proof = span.solve(_graph(1), a, max_terms=1, limit=1, nodes=10, attempts=2)
    assert not found and proof["status"] == "infeasible_in_dictionary"
    assert proof["work"]["fits"] == 0


def test_does_not_promote_unknown_or_repurpose_existing_names():
    d = _matrix([[1.0]], [2.0])
    args = {"max_terms": 1, "limit": 1, "nodes": 10, "attempts": 2}
    assert (
        span.solve(_graph(1), d, approve=lambda *_: False, **args)[1]["status"]
        == "incomplete"
    )
    with pytest.raises(ValueError):
        span.solve(_graph(2), d, **args)
    bad = search.Problem(Graph(states=frozenset({"af_span_0"})), _graph(1).edits)
    with pytest.raises(ValueError):
        span.solve(bad, d, **args)
