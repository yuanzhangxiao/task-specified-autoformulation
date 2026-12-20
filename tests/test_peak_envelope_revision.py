"""Generic input roles, post-fit gates and matched loss gradients."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.closed_response import structure
from scripts.peak_envelope import revision
from tests.test_closed_response_structure import TASK, solution

pytest.importorskip("casadi")


def test_regions_and_tangent():
    rows, true = solution()
    c = structure.contracts(TASK, rows)
    parent = deepcopy(true)
    parent["coefficients"]["response_rate"] *= 1.23
    parent["coefficients"]["drive0_1"] *= 0.52
    obj = revision.Task(c, rows, parent)
    assert obj.matches
    old = obj.report(obj.point)
    exact = obj.report(revision.dynamics.vector(true["graph"], true["coefficients"]))
    assert revision.evaluate(old, exact, "f")["accept"]
    assert not revision.evaluate(exact, old, "f")["accept"]
    assert old["turns"] and exact["turns"]
    assert revision.choose(old, {"a": old, "b": exact}, "f")["winner"] == "b"
    op = obj.solver(1)
    direction = np.random.default_rng(7).normal(size=len(obj.point))

    def run(k):
        return obj.blocks(np.stack(op(obj.point + k * direction)), "peaks")

    ref = run(0.0)
    for v, a, b in zip(ref, run(1.0e-7), run(-1.0e-7), strict=True):
        np.testing.assert_allclose(
            v[:, 1:] @ direction, (a[:, 0] - b[:, 0]) / 2.0e-7, atol=1.0e-6, rtol=1.0e-5
        )
    q = obj.run("peaks", obj.point, 1, 7)
    assert q["steps"] and q["steps"][-1]["realized"] < 1


def test_unexcited_port_and_dropped_peak():
    rows, m = solution(False)
    c = structure.contracts(TASK, rows)
    obj = revision.Task(c, rows, m)
    assert not obj.matches
    report = obj.report(obj.point)
    trial = deepcopy(report)
    case = next(iter(trial["stage"]["pulses"]["features"]))
    trial["stage"]["pulses"]["features"][case]["p"]["error"] = True
    trial["stage"]["nmse"] -= 0.1
    assert "lost_peak" in revision.evaluate(report, trial, "f")["reasons"]
