"""Numerical derivatives, identifiability and response protections."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.forecast_all.score import _scales
from scripts.graph_gains import local
from scripts.graph_speed.solver import Solver
from tests.test_graph_gains_flow import InputGraph, case


def setup():
    model, on, c = case()
    on["inputs"]["w"][0] = 10.0
    off = deepcopy(on)
    off["inputs"]["w"] = [10.0] * len(on["time"])
    gate = InputGraph(model, "w", True)
    truth = Solver(gate, [on, off], [], factor=4, tangent=False).predict(
        np.array([-2.4, 1.6, np.log(6.0)])
    )
    rows = [
        {
            **{k: v for k, v in e.items() if k != "initial"},
            "targets": y,
            "trajectory_id": f"train_{j}",
        }
        for j, (e, y) in enumerate(zip([on, off], truth, strict=True))
    ]
    c.update(
        {
            "scales": _scales(rows),
            "domains": {},
            "driver": {"events": {}, "driver": "f"},
        }
    )
    simple = InputGraph(model, "w", False)
    old, _ = local.evaluate(simple, simple.position, rows, c)
    return model, rows, c, old


def test_require_a_match():
    m, r, _, s = setup()
    assert local.contrasts(r, s, m)["w"]
    for key in ["auxiliaries", "targets", "inputs"]:
        other = deepcopy(r)
        k = next(iter(other[0][key]))
        other[0][key][k][0] += 0.01
        assert not local.contrasts(other, s, m)
    m["graph"]["ports"] = [[]]
    assert not local.contrasts(r, s, m)


def test_derived_difference_and_automatic_memory_choice():
    model, rows, c, prior = setup()
    pairs = local.contrasts(rows, prior, model)["w"]
    g = InputGraph(model, "w", True)
    objective = local.Difference(g, rows, prior, pairs)
    initial = objective.initial
    value = objective.matrix(initial)
    assert value[:, 0] @ value[:, 0] == pytest.approx(
        local.responses(prior, pairs)["loss"], rel=1e-5
    )
    direction = np.array([2.0, 0.38, 0.7])
    z = initial + direction
    diff = (
        objective.matrix(z + 1e-6 * direction)[:, 0]
        - objective.matrix(z - 1e-6 * direction)[:, 0]
    ) / 2e-6
    np.testing.assert_allclose(
        diff, objective.matrix(z)[:, 1:] @ direction, atol=2e-6, rtol=1e-5
    )
    alternatives = {
        str(lag): local.attempt(model, rows, c, prior, "w", pairs, lag)
        for lag in (False, True)
    }
    assert local.choose(alternatives) == "True"
    trial = alternatives["True"]
    assert trial["solver"]["evaluations"] <= local.BUDGET
    assert trial["review"]["revised"]["loss"] < 1e-11
    assert trial["model"]["rate_per_time"] == pytest.approx(1.5, rel=1e-3)
    assert local.choose({"failed": {"failure": "bad mesh"}}) is None


def test_preserve_successful_response_and_sign():
    model, rows, _, prior = setup()
    keys = local.contrasts(rows, prior, model)["w"]
    new = deepcopy(prior)
    new["nmse"] *= 0.5
    p = next(c for c in new["changes"] if c["informative"])
    p["relative_rmse"] *= 0.1
    p["shape"]["peak_error"] += 1e-4
    trial = local.compare(prior, new, keys, True)
    assert trial["setbacks"] and not trial["accepted"]
    assert not local.compare(prior, new, keys, False)["accepted"]
