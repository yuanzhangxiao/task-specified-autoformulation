"""Explicit signed response revisions and their numerical derivatives."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.graph_family import edits, flow
from scripts.orion_cycles import oscillator, search
from scripts.orion_feedback.data import Event

pytest.importorskip("casadi")


def test_grammar_and_zero_containment():
    p = search.initial(False, 1, None)
    terms = tuple(edits.MENU)
    assert len(terms) == 144
    assert len({edits.MENU[k] for k in terms}) == len(terms)
    assert [sum(len(f) == d for _, f in edits.MENU.values()) for d in [1, 2, 3]] == [
        10,
        44,
        90,
    ]
    assert not any("Q" in k for k in terms if k.startswith("readout"))
    formula = edits.describe(terms)
    assert all(f"coefficient[{k}]" in "\n".join(formula.values()) for k in terms)
    assert "E_readout" in formula["dy/ds"]
    z = [0.2, 0.4, -0.2, 0.1]
    expected = oscillator.field(z, 0.5, p)
    np.testing.assert_allclose(
        edits.field(z, 0.5, np.r_[p, np.zeros(len(terms))], terms), expected
    )
    for bad in [(terms[0], terms[0]), ("readout/Q",)]:
        with pytest.raises(ValueError):
            edits.bounds(bad)


def test_all_faces_remain_inward():
    rng = np.random.default_rng(1325)
    terms = tuple(edits.MENU)
    for p in rng.uniform(*edits.bounds(terms), size=(33, len(edits.names(terms)))):
        u = rng.normal()
        for sign in (-1.0, 1.0):
            for j, val in enumerate((1 / p[9], 1.0, 1.0, (abs(p[12]) + p[13]) / p[1])):
                z = rng.uniform(-1, 1, 4)
                z[0] /= p[9]
                z[j] = val * sign
                assert edits.field(z, u, p, terms)[j] * sign <= 1e-10


def test_irregular_resets_extensions_and_initialization():
    t = np.array([0.2, 0.33, 0.38, 0.45, 0.54, 0.7, 0.83, 1.0, 1.4])
    data = [Event(t, np.sin(4 * t), np.array([0.4])), Event(t, -t, np.array([-0.2]))]
    grid = flow.Inputs(data)
    p = search.initial(True, -1, None)
    z = flow.Flow(grid, ()).evaluate(p)[:, 0]
    expected = np.concatenate([oscillator.replay(e, p, 1)[1:] for e in data])
    np.testing.assert_allclose(z, expected, atol=1e-13)
    terms = ("recovery/MM", "storage/Qx", "activation/MQv", "speed/xx", "readout/Mv")
    point = np.r_[p, -0.3, 0.2, 0.17, 0.9, 0.05]
    f = flow.Flow(grid, terms)
    val = f.evaluate(point)
    y = flow.Flow(grid, terms, jac=False).evaluate(point)
    np.testing.assert_allclose(val[:, 0], y[:, -1], atol=1e-13)
    for i, change in enumerate(np.eye(len(point)) * 1.0e-6):
        num = (
            f.evaluate(point + change)[:, 0] - f.evaluate(point - change)[:, 0]
        ) / 2e-6
        np.testing.assert_allclose(val[:, 1 + i], num, atol=1e-8, rtol=1e-5)
    more = tuple(t for t in edits.MENU if t not in terms)[:17]
    full = flow.Flow(grid, terms + more).evaluate(np.r_[point, np.zeros(len(more))])
    np.testing.assert_allclose(
        flow.linearize(grid, terms, point, more, batch=5), full, atol=1e-12
    )
    with pytest.raises(ValueError):
        f.evaluate(np.r_[point, 3.0])
