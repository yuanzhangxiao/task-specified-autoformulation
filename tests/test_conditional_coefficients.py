"""Structural affine blocks and conditional fits on public training rollouts."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.conditional_coefficients import choose, profile
from tests.test_trajectory_function_fitting import problem


def _linear():
    graph, formula, rows, _ = problem()
    formula["parameters"] = {"a": 1.0, "b": 0.0, "k": 0.3, "d": 0.0}
    formula["equations"].update(y="a*x", output="y+sin(u)+b")
    formula["initializers"]["y"] = "d*state0_x"
    return {"graph": graph, "formula": formula}, rows


def test_products_and_nested_initializers():
    spec, rows = _linear()
    assert choose(spec, ["a", "d", "k", "b"]) == ["a", "b", "d"]
    assert choose(spec, ["k", "b", "d"]) == ["b", "d", "k"]
    with pytest.raises(ValueError, match="jointly affine"):
        profile(spec, rows, {"output": 1}, 1, ["a", "k"])
    rules = spec["graph"]["initializers"]
    rules["x"] = {"mode": "value"}
    f = spec["formula"]
    f["initializers"]["x"] = "r"
    f["parameters"]["r"] = 0.0
    # r in the hidden initial value is multiplied by d and a, even at zero.
    assert choose(spec, list(f["parameters"])) == ["a", "b", "d"]
    rules["x"]["scope"] = "trajectory"
    with pytest.raises(ValueError, match="shared"):
        choose(spec, ["d"])


def test_feedback_path_forbids_an_otherwise_linear_gain():
    spec, _ = _linear()
    spec["formula"]["equations"]["x"] = "k*u-sin(output)"
    spec["graph"]["sources"]["x"].append("output")
    assert choose(spec, ["k", "d", "a", "b"]) == []
    spec["formula"]["equations"]["x"] = "k*u-output/exp(a)"
    assert choose(spec, ["k", "d", "a", "b"]) == ["b", "d", "k"]
    spec["formula"]["equations"]["x"] = "k*u-b*output"
    # b enters the state through feedback and multiplies the readout.
    assert choose(spec, ["k", "d", "a", "b"]) == ["d", "k"]
    spec["formula"]["equations"]["x"] = "k*u+output**2"
    assert choose(spec, ["k"]) == []


def test_replay_recovers_an_analytic_gain_and_keeps_the_start_immutable():
    spec, rows = _linear()
    before = deepcopy(spec)
    r = profile(spec, rows, {"output": 2}, 3, ["b", "d", "k"])
    assert spec == before and r["rollouts"] == 5
    assert r["loss"] < 1e-24 < r["before"] and r["rank"] == 3
    assert r["parameters"] == pytest.approx({"a": 1, "d": 1, "b": 0, "k": 1.5})
    # A single output offset must average events, even for unequal lengths.
    spec["formula"]["parameters"] = {"a": 1, "d": 1, "b": 0, "k": 1.5}
    for i, row in enumerate(rows):
        n = 3 + i
        row["time"] = row["time"][:n]
        row["inputs"]["u"] = row["inputs"]["u"][:n]
        y = row["targets"]["output"][:n]
        y[0] = 999  # Initial observations are excluded from training NMSE.
        row["targets"]["output"] = (np.array(y) + 2 * i).tolist()
    out = profile(spec, rows, {"output": 2}, 1, ["b"])
    assert out["loss"] == pytest.approx(0.25)
    assert out["parameters"]["b"] == pytest.approx(1.0)
    assert profile(spec, rows, {"output": 2}, 1, [])["status"] == "empty"


def test_bad_inputs_and_no_replay_never_improve_a_diagnostic(monkeypatch):
    spec, rows = _linear()
    for names in (["f"], ["k", "k"]):
        with pytest.raises(ValueError, match="coefficient"):
            choose(spec, names)
    with pytest.raises(ValueError, match="scales"):
        profile(spec, rows, {"output": 0}, 1, ["b"])
    monkeypatch.setattr(
        np.linalg, "lstsq", lambda *_a, **_kw: (np.array([1e20]), None, 1, None)
    )
    r = profile(spec, rows, {"output": 1}, 1, ["b"])
    assert r["status"] == "fallback" and r["loss"] == r["before"]
    rows[0]["trajectory_id"] = "val_x"
    with pytest.raises(ValueError, match="train"):
        profile(spec, rows, {"output": 1}, 1, ["b"])
