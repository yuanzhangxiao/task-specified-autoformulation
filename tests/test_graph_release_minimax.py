"""Exact separation for bounded observations on finite graph dictionaries."""

from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from scripts.graph_release import minimax as m


def problem(k):
    return m.search.Problem(
        m.Graph(),
        tuple(
            m.search.Edit(str(i), m.Graph(edges=frozenset({(str(i), "y")})))
            for i in range(k)
        ),
    )


def test_maximum_residual_refit_can_recover_a_least_squares_miss():
    data = m.Matrix(
        np.ones((3, 1)), np.array([10.0, 10.0, 11.8]), np.full(3, 10.0), 1.0
    )
    assert not data.valid((0,), (0.6,))
    result = m.fit(data, (0,))
    assert result.gains == pytest.approx((0.9,))
    assert result.proof is None and data.valid((0,), result.gains)
    assert m.fit(data, ()).proof.minimum_error > 1


def test_certified_sparse_witness_for_omitted_argument():
    x = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 1.0], [3.0, 6.0, 0.0]])
    y = np.array([2.0, 2.0, 0.0])
    d = m.Matrix(x, y, np.zeros(3), 0.1)
    result = m.fit(d, (0,))
    assert result.gains is None and result.proof.any_of == (2,)
    q = result.proof
    assert m.verify(d, q.rows, q.coefficients) == q
    assert q.minimum_error > Fraction(1, 10)
    equal = m.Matrix(x, np.array([1.0, -1.0, 0.0]), np.zeros(3), 1.0)
    assert m.verify(equal, (0, 1), (1, -1)) is None
    assert m.fit(equal, ()).gains == ()
    with pytest.raises(ValueError):
        m.verify(d, (0, 0), (1, -1))


def test_solve_against_independent_exhaustion_and_check_every_cut():
    rng = np.random.default_rng(123)
    for i in range(8):
        x = rng.integers(-3, 4, size=(9, 6)).astype(float)
        y = x[:, 0] - 0.5 * x[:, 5] + 0.25 * x[:, 1]
        y += rng.normal(size=len(y)) * (0.005 if i % 2 else 0.6)
        d = m.Matrix(x, y, np.zeros_like(y), 0.2)
        brute = []
        for j in range(4):
            for cols in combinations(range(6), j):
                if m.fit(d, cols).gains is not None:
                    brute.append(cols)
        a, r = m.solve(problem(6), d, max_terms=3, limit=4, nodes=200, attempts=100)
        assert r["status"] in {"minimum_cost", "infeasible_in_dictionary"}
        assert r["upper"] == (len(brute[0]) if brute else None)
        assert all(d.valid(indices, gains) for indices, gains in a.items())
        for cut in r["cuts"]:
            assert all(set(cut["any_of"]) & set(cols) for cols in brute)


def test_mechanism_required_and_data_cut_act_together():
    x = np.eye(8)
    y = x[:, 0] + x[:, 1] + x[:, 7]
    base = problem(8)
    d = m.Matrix(x, y, np.zeros(8), 0.001)
    args = {"max_terms": 3, "limit": 4, "nodes": 200, "attempts": 120}
    a, r = m.solve(base, d, **args)
    b, s = m.solve(base, d, learn=False, **args)
    assert a == b and r["upper"] == 3
    assert r["work"]["fits"] == 1 < s["work"]["fits"]
    denied = m.search.Problem(
        base.base, base.edits, forbidden=frozenset({m.Fact("7", "y")})
    )
    assert m.solve(denied, d, **args)[1]["status"] == "infeasible_in_dictionary"
    assert (
        m.solve(base, d, learn=False, **(args | {"attempts": 1}))[1]["status"]
        == "incomplete"
    )
    unverified = m.solve(base, d, **args, approve=lambda *_: False)[1]
    assert unverified["status"] == "incomplete" and unverified["unknown_supports"] == 1


def test_lp_failure_cannot_certify_infeasibility(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(m, "linprog", lambda *a, **kw: SimpleNamespace(success=False))
    d = m.Matrix(np.ones((2, 1)), np.ones(2), np.zeros(2), 0.01)
    _, r = m.solve(problem(1), d, max_terms=1, limit=1, nodes=8, attempts=8)
    assert r["status"] == "incomplete" and r["minimum_unresolved_cost"] == 1
    with pytest.raises(ValueError):
        m.solve(problem(2), d, max_terms=2, limit=1, nodes=8, attempts=8)
