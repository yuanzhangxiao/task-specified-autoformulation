"""Numerical controls independent of the study's hidden equations."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.curve_families import positive, subsets
from scripts.open_expansion import design, profile, proposals


def controls():
    rows, _ = positive.simulate("linear", 912, 5)
    names = ("u", "v")
    slots = {k: {"center": 0.0, "scale": 1.0} for k in names}
    d = design.build(rows, names, slots, positive.RATE, 1.0)
    return rows, names, slots, d


def test_convolution_sparse_grids_multichannel_and_no_peeking():
    rows, _, slots, _ = controls()
    slots = dict(slots, z=slots["v"])
    for row in rows:
        row["time"] = np.linspace(0, 2, len(row["time"])) ** 2
        row["inputs"]["z"] = np.cos(row["time"])
        row["targets"]["y"][0] = 1.0
    d = design.build(rows, tuple(slots), slots, 0.2, 2.0)
    a, b = subsets.design(rows, "y", tuple(slots), (), 0.2, 2.0, 16)
    np.testing.assert_allclose(a, d.weights[:, None] * d.parent(), atol=1e-10)
    np.testing.assert_allclose(b, d.weights * d.target(rows, "y"), atol=1e-10)
    model = {"beta": [0.12, 0.35, -0.31, 0.15], "terms": []}
    masked = [{"time": r["time"], "inputs": r["inputs"]} for r in rows]
    np.testing.assert_allclose(
        d.predict([1.0] * 5, model),
        design.build(masked, tuple(slots), slots, 0.2, 2.0).predict([1.0] * 5, model),
    )
    bad = deepcopy(rows)
    bad[0]["time"][2] = 0
    with pytest.raises(ValueError, match="ordered"):
        design.build(bad, tuple(slots), slots, 0.2, 2.0)


def test_control_continuous_search_and_failure():
    rows, names, _, d = controls()
    term = {
        "family": "cos(A*X+B*Y)",
        "scales": [1.0, 1.0],
        "theta": [1.375, -2.453],
        "arguments": names,
    }
    values = d.predict([0.0] * 5, {"beta": [0.35, -0.8, 0.03, 1.2], "terms": [term]})
    for row, y in zip(rows, values, strict=True):
        row["targets"]["y"] = [0.0, *y]
    p = profile.Problem.make(d, rows, "y")

    def run(text):
        return profile.optimize(p, text, names, (1.0, -0.4), "test")

    r = run(term["family"])
    assert r["profile_loss"] < 1e-18 and r["evaluations"] <= profile.BUDGET
    assert run("cos(X+Y)")["profile_loss"] < 1e-18
    assert run("log(X)")["status"] == "no_valid_profile"
    assert run("not_registered(X)")["status"] == "unregistered_function"
    assert run("np.tan(X)")["status"] == "invalid_expression"
    assert len(set(proposals.deterministic())) == 150
