"""A centered, zero history confers exact protection throughout a graph."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.closed_response import audit, dynamics
from scripts.graph_gains.flow import InputGraph
from scripts.graph_speed.solver import Solver
from tests.test_graph_speed_solver import example


def case():
    baseline, request = example("compact")
    c = {"clauses": [[["w", "q", "path"]]], "forbidden": [], "unvaried": []}
    return baseline.model, request, c


def test_reference_protected_for_any_gains_and_new_measured_start():
    original, event, c = case()
    zero = deepcopy(event)
    zero["inputs"]["w"] = [10.0] * len(event["time"])
    zero["initial"]["q"] += 0.74
    control = dynamics.simulate(original, [event, zero])
    for lag in (False, True):
        graph = InputGraph(original, "w", lag)
        op = Solver(graph, [event, zero], [], factor=4, tangent=False)
        initial = op.predict(graph.position)
        for a, b in zip(control, initial, strict=True):
            for k in a:
                np.testing.assert_allclose(a[k], b[k], atol=1e-12, rtol=0.0)
        point = graph.position.copy()
        point[0] = 0.2
        if lag:
            point[1:] = [1.4, np.log(9.0)]
        predicted = op.predict(point)
        assert predicted[1] == initial[1]
        assert not np.allclose(predicted[0]["q"], initial[0]["q"])
        assert graph.check(c, point)["passed"]
        c2 = c | {"forbidden": [["w", "q", "path"]]}
        assert not graph.check(c2, point)["passed"]
        if lag:
            assert not graph.check(c, graph.position)["passed"]
            assert graph.description(point)["rate_per_time"] == pytest.approx(9 / 4)
            assert not graph.check(
                c | {"forbidden": [["w", "q", "delayed_path"]]}, point
            )["passed"]


def test_input_bounds_and_independent_solver():
    model, event, c = case()
    g = InputGraph(model, "w", True)
    p = np.array([1.0, -0.7, np.log(5)])
    k = Solver(g, [event], [], factor=4, tangent=True)
    direct = g.independent(event, p, [])
    primary = k.predict(p)[0]
    for name in direct:
        np.testing.assert_allclose(direct[name], primary[name], rtol=1e-5, atol=1e-6)
    h = np.array([0.3, 0.42, -0.4])
    exact = k(p)[0][..., 1:] @ h
    finite = (k(p + 1e-6 * h)[0][..., 0] - k(p - 1e-6 * h)[0][..., 0]) / 2e-6
    np.testing.assert_allclose(finite, exact, rtol=1e-4, atol=1e-7)
    assert not g.check(c, [0.0, 1.0, 1.0])["passed"]
    for bad in [[1, 2], [2, 3, 1e8], [1, 0, float("nan")]]:
        with pytest.raises(ValueError):
            g.description(bad)
    with pytest.raises(ValueError):
        InputGraph(model, "unknown", False)


def test_serialize_real_root_audit(monkeypatch):
    model, _, c = case()
    g = InputGraph(model, "w", False)
    for x in (-1.0, 1.0):
        monkeypatch.setattr(audit, "stability", lambda *_, value=x: np.float64(value))
        result = json.loads(json.dumps(g.check(c, g.position), allow_nan=False))
        assert result["core"]["eligible"] is (x < 0)
