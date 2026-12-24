from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.transfer_hybrid import modes as m
from scripts.transfer_hybrid import operators as op
from scripts.transfer_hybrid.signals import MODES


@pytest.mark.parametrize("kind", MODES)
@pytest.mark.parametrize("k", [0.008, 0.65, 2.2])
def test_exact_mode_against_piecewise_ivp(kind, k):
    samples = np.random.default_rng(831).normal(size=15)
    state = [0.0, 0.0, 0.0, 0.0, 0.0]
    outputs = []
    for i, u in enumerate(samples):
        a, b, c, d, e = state
        outputs.append(
            {
                "lag": a,
                "cascade": b,
                "adapt": a - b,
                "ring": c,
                "velocity": d,
                "integral": e,
            }[kind]
        )

        def derivative(_, s, u=u):
            z, w, p, q, _acc = s
            return [k * (u - z), k * (z - w), k * q, k * (u - p - 0.4 * q), u]

        state = solve_ivp(derivative, [i, i + 1], state, rtol=1e-11, atol=1e-13).y[
            :, -1
        ]
    np.testing.assert_allclose(m.mode(samples, kind, k), outputs, atol=2e-10)
    v = samples.copy()
    v[5:] += 7
    np.testing.assert_equal(m.mode(v, kind, k)[:6], m.mode(samples, kind, k)[:6])


@pytest.mark.parametrize("kind", MODES)
def test_hidden_mode_edges_follow_both_sources(kind):
    t = m.Term("x1-x2", kind)
    g = m.graph((t,), 2)
    assert g["dimension"] == t.dimension
    assert all([u, "y", "delayed_path"] in g["facts"] for u in ["x1", "x2"])
    assert ["x2", "y", "memory"] not in m.graph((replace(t, mode="direct"),), 2)[
        "facts"
    ]
    with pytest.raises(ValueError):
        m.graph((replace(t, driver="x1*reserved"),), 2)


def test_check_operator_reject_code_duplicate_and_improper_domain():
    states = [{"driver": "x1", "mode": "lag"}]
    raw = [
        "X**2+9",
        "f(X)=arctan(X)",
        "X/(1+abs(X))",
        "Y",
        "sqrt(X)",
        "open()",
        "-99*atan(x)",
        "X*0",
        "X**-1",
        "X+A",
    ]
    extra, log = op.review(states, {"h1": raw})
    assert extra == {("x1", "lag"): ("arctan(X)",)}
    assert [r["status"] for r in log] == ["equivalent", "usable", "equivalent"] + [
        "rejected"
    ] * 3 + ["equivalent", "rejected", "rejected", "equivalent"]
    t = m.Term("x1", "lag", "arctan(X)")
    pulse = m.pulse(t, -1, 20)
    assert m.agrees({"sign": "negative", "doubling": "less"}, pulse)
    assert m.pulse(m.Term("x1", "adapt"), 1, 15)["doubling"] == "twice"
    assert m.pulse(m.Term("x1", "lag", "X^2", True), 1, 15)["doubling"] == "more"


def test_holding_latest_level_is_not_lookahead():
    series = np.random.default_rng(11).uniform(-1, 1, (2, 20, 3))
    t = (
        m.Term("x1*x3", "adapt", "tanh(A*X)", True, 0.34, 0.55),
        m.Term("x2", "direct"),
    )
    columns = m.matrix(m.controls(series, [1, 1, 1]), t)
    for j, k in pairwise([0, 6, 11, 16]):
        part = m.matrix(m.controls(series[:, :k], [1, 1, 1]), t)
        np.testing.assert_allclose(
            part.reshape(2, k, -1)[:, j:], columns.reshape(2, 20, -1)[:, j:k]
        )
