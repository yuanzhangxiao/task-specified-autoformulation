"""Loop closure keeps measured starts separate from later observations."""

import numpy as np
import pytest

from scripts.graph_family import feedback as f
from scripts.orion_cycles import search as base

pytest.importorskip("casadi")


def panel():
    t = np.linspace(0, 2, 21)
    d = [f.data.Event(t, np.cos(i * t), np.sin(t) * i + i) for i in (1, -1)]
    return (
        f.optimize.Panel(d),
        np.r_[base.initial(False, 1, 0.4), 0.25],
        ("activation/Mx",),
    )


def test_every_new_term_is_nested_and_points_inward():
    a, p, terms = panel()
    assert f.candidates() == ("m", "x", "v")
    original = f.flow.Flow(a.grid, terms).evaluate(p)
    for j, receiver in enumerate(f.candidates()):
        nested = f.simulate(a.grid, terms, receiver, np.r_[p, 0], jac=True)
        np.testing.assert_allclose(nested[:, :-1], original, atol=1e-11)
        q = np.r_[p, -0.5]
        dy = f.simulate(a.grid, terms, receiver, q, jac=True)[:, 1:]
        for index in (1, 9, 10, 11, -2, -1):
            step = np.zeros_like(q)
            step[index] = 1e-6
            diff = (
                f.simulate(a.grid, terms, receiver, q + step)
                - f.simulate(a.grid, terms, receiver, q - step)
            ) / 2e-6
            np.testing.assert_allclose(diff[:, -1], dy[:, index], atol=1e-8, rtol=1e-5)
        for sign in (-1, 1):
            state = [0.0, 0.1, 0.3, 4.0]
            state[j] = sign / (p[9] if j == 0 else 1.0)
            result = f.field(state, 0.7, q.tolist(), terms, receiver)
            assert result[j] * sign <= 1e-10
        assert f.check(a, terms, receiver, np.r_[p, 0])[
            "training_nmse"
        ] == pytest.approx(a.audit(terms, p)["training_nmse"])


def test_cap_pin_and_outcome_firewall():
    a, p, terms = panel()
    fit = f.solve(a, terms, p, "v", True, cap=4)
    assert fit["start"][-1] == 0.0 and fit["point"][1] == p[1]
    assert 0 < fit["calls"] <= 4
    with pytest.raises(ValueError):
        f.solve(a, terms, p, "y", True)
    info = {
        "input": "u",
        "target": "y",
        "orientation": [1, 1],
        "scales": {
            "time": 1.0,
            "output": 1.0,
            "output_origin": 0.0,
            "input": 1.0,
            "input_origin": 0.0,
        },
    }
    curve = {
        "inputs": {"u": [0.0, 1.0, 0.5]},
        "initial": {"y": 0.2},
        "auxiliaries": {},
        "covariates": {},
        "time": [0.0, 0.1, 1.0],
    }
    model = f.export(info, fit, "v")
    out = f.forecast(model, curve)
    assert not out["review"] and out["predicted"][0] == 0.2
    with pytest.raises(ValueError):
        f.forecast(model, curve | {"targets": {"y": [0.2, 0.1, 0.0]}})
    model["feedback"]["gain"] = 4.0
    with pytest.raises(ValueError):
        f.forecast(model, curve)
