"""Test hidden-state clocks on feedback graphs and shared transport chains."""

import numpy as np
import pytest

from autoformalism.staged_topology import content_hash
from scripts.closed_response import dynamics
from scripts.graph_speed.graph import TYPES, Graph
from scripts.graph_speed.solver import Solver
from tests.test_closed_response_dynamics import law

pytest.importorskip("casadi")


def example(kind):
    if kind == "compact":
        g, p, e = law()
        params = {
            name: float(v) for (name, _, _), v in zip(dynamics.names(g), p, strict=True)
        }
        return Graph(kind, {"graph": g, "coefficients": params}), e
    model = TYPES[kind][0]
    p = [
        1.8,
        0.51,
        1.1,
        0.96,
        0.7,
        0.3,
        -0.7,
        0.2,
        -0.8,
        0.6,
        0.12,
        -0.48,
        0.09,
        1.41,
        1.2,
        0.2,
        0.33,
        0.28,
        -0.22,
        0.08,
        0.25,
        -0.19,
    ]
    orig = {
        "protocol": model.VERSION,
        "input": "u",
        "target": "r",
        "equations": model.equations(),
        "parameters": dict(zip(model.NAMES, p, strict=True)),
        "orientation": [1, -1],
        "scales": {
            "input": 1.0,
            "output": 2.0,
            "time": 1.0,
            "input_origin": 0.0,
            "output_origin": 0.1,
        },
        "structure": {"contrast": {"decay": 0.51}},
    }
    orig["artifact_sha256"] = content_hash(orig)
    t = np.linspace(0, 3, 51)
    req = {
        "time": t.tolist(),
        "inputs": {"u": np.sin(t).tolist()},
        "initial": {"r": 0.15},
        "auxiliaries": {},
        "covariates": {},
    }
    return Graph(kind, orig), req


@pytest.mark.parametrize("kind", ["cycle", "compact", "oscillator"])
def test_site_flows_match_independent_replay_and_sensitivities(kind):
    g, e = example(kind)
    sites = g.candidates()
    assert len(sites) >= 2 and all(set(s.members) <= set(g.hidden) for s in sites)
    point = g.init(1)
    site = [sites[0]]
    point[-1] = -0.5
    s = Solver(g, [e, e], site, factor=2)
    a, b = s(point)
    np.testing.assert_allclose(a, b)
    move = np.random.default_rng(42).normal(size=len(point))
    delta = (
        s(point + 1e-6 * move)[0][..., 0] - s(point - 1e-6 * move)[0][..., 0]
    ) / 2e-6
    np.testing.assert_allclose(a[..., 1:] @ move, delta, rtol=2e-5, atol=4e-8)
    curves = s.predict(point)[1]
    ref = g.independent(e, point, site)
    for k, y in curves.items():
        np.testing.assert_allclose(y, ref[k], atol=2e-7, rtol=2e-6)
    g.validate(point, site)
    if kind != "compact":
        assert g.unpack(point)[1] == 0.51
    with pytest.raises(ValueError, match="amendment"):
        g.validate(g.init(2), sites[:2])
    point[-1] = 1
    with pytest.raises(ValueError, match="coefficient"):
        g.independent(e, point, site)
    with pytest.raises(ValueError, match="Parameter"):
        s(g.init(0))


def test_parent_mutation_rejected():
    g, e = example("oscillator")
    g.model["parameters"]["extra"] = 1
    with pytest.raises(ValueError, match="Changed feedback"):
        Graph("oscillator", g.model)
    with pytest.raises(ValueError, match="schema"):
        Solver(g, [{**e, "targets": {"r": [999.0]}}], [])
