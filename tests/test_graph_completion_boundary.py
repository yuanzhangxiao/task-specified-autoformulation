"""A measured-start counterexample must be distinct from a boundary search miss."""

import numpy as np
import pytest

from scripts.graph_completion import boundary, validate


def _flow(tag, *roles):
    return {"effects": [tag], "factors": list(roles), "shape": "level"}


def toy(major):
    # dv = a² - 2 az + k z² - v, dz = b-z. The steady driver b=1/2
    # keeps the common preparation exactly. At a=b a negative source occurs
    # for k<1. The old initial state must still be rolled forward.
    return {
        "model": {
            "hidden": ["signed"],
            "flows": [
                _flow("+y1", "u1", "u1"),
                _flow("-y1", "u1", "z1"),
                _flow("+y1", "z1", "z1"),
                _flow("-y1", "y1"),
                _flow("+z1", "u2"),
                _flow("-z1", "z1"),
            ],
        },
        "result": {"theta": [1, 2, major, 1, 1, 1, 0.5]},
    }


def test_fixed_preparation_counterexample():
    aliases = {"u1": "first", "u2": "second", "y1": "output"}
    point = toy(0.5)
    out = boundary.challenges(aliases, point, "y1", [-1, -1], [1, 1])
    first = out[0]
    assert first["mode"] == "prepared"
    assert first["boundary_source"] == pytest.approx(-0.125)
    assert first["drive"] == pytest.approx({"first": 0.5, "second": 0.5})
    assert first["decay"] == pytest.approx(1)
    eq = validate.system(aliases, point)
    q = {
        "inputs": {k: [v] * 3 for k, v in first["drive"].items()},
        "auxiliaries": {},
        "covariates": {},
        "initial": {"output": 0.5},
        "time": [0, 1, 3],
    }
    y = validate.replay(eq, (dict.fromkeys(aliases.values(), 1), 1), q)["output"]
    assert np.allclose(y, -0.125 + 0.625 * np.exp(-np.array(q["time"])))
    assert y[1] > 0 > y[-1]


def test_no_negative_witness_and_unsupported_system():
    aliases = {"u1": "a", "u2": "b", "y1": "v"}

    def check(point):
        return boundary.challenges(aliases, point, "y1", [-1, -1], [1, 1])

    assert not check(toy(1))
    assert not check(toy(2))
    p = toy(0.5)
    p["model"]["flows"][-1] = _flow("-z1", "y1")
    assert not check(p)
    assert not check(None)
    assert not check(toy(0.5) | {"addition": {"tree": "unparsed"}})
    assert not boundary.challenges(aliases, toy(0.5), "y1", [0.2, -1], [0.3, -0.5])
