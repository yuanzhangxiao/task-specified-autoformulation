"""Independent scalar and multi-state adaptive replays, including unequal intervals."""

from dataclasses import asdict

import numpy as np
import pytest

from scripts.feedback_paths import graph, integrate
from scripts.feedback_paths.integrate import inputs
from scripts.graph_completion import offers, validate
from tests.test_graph_completion_numeric import artificial


def test_starts_covariates_clock_and_shared_flow():
    # x and q are normalized by 2 and 4. The public clock scale is 0.5.
    model = graph.Model(
        ("signed",),
        (
            graph.Flow(("-z1", "+y1"), "level", ("z1",), False),
            offers.process("y1", ("u1",)),
        ),
    )
    p = {"model": asdict(model), "result": {"theta": [0.4, -0.1, 1.25]}}
    eq = validate.system({"y1": "x", "u1": "q"}, p)
    q = {
        "time": [0, 0.2, 1.2, 2.5],
        "initial": {"x": 1},
        "auxiliaries": {},
        "inputs": {},
        "covariates": {"q": -4},
    }
    x = validate.replay(eq, ({"x": 2, "q": 4}, 0.5), q)["x"]
    s = np.array(q["time"]) * 2
    ref = 1 + 2 * (1.25 * (1 - np.exp(-0.4 * s)) + 0.1 * s)
    assert np.allclose(x, ref, atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="schedule"):
        validate.replay(eq, ({}, 1), q | {"targets": {}})
    with pytest.raises(ValueError, match="coefficients"):
        validate.system({"y1": "x", "u1": "q"}, p | {"result": {"theta": [1, 2, 3, 4]}})


def test_independent_timing_and_signal_replay():
    p, parent, point = artificial(repeated=True)
    eq = validate.system(p.data.brief.keys, point)
    scales = validate.units(p.data.rows)
    assert scales == (p.data.data.info["scale"], p.data.data.info["duration"])
    batch = [inputs(row) for row in p.data.rows]
    field = integrate.Field.build(p.data.brief, parent)
    mesh = p.data.data.mesh
    state, _ = integrate.Integrator(field, mesh, 64).run(
        np.asarray(point["result"]["theta"])
    )
    curves = mesh.outputs(state, batch, ["position"])
    for q, y in zip(batch, curves, strict=True):
        expected = validate.replay(eq, scales, q)
        delta = validate.discrepancy(y, expected, {"position": 1})
        assert delta["max_sd"] < 1e-8
    with pytest.raises(ValueError):
        validate.discrepancy({"a": [3, 4]}, {"a": [2, 4]}, {"a": 1})
