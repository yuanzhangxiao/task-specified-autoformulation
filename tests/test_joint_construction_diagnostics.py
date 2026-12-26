"""Arithmetic on synthetic trajectories, coverage and fallback accounting."""

import math

import pytest

from scripts.joint_construction import diagnostics, reintegrate


def test_independent_loss_excludes_start_and_catches_incomplete_output():
    assert diagnostics.loss({"x": [5, 0, 2]}, {"x": [5, 2, 2]}, {"x": 2.0}) == {
        "x": 0.5
    }
    for curve in ([5, 1], [4, 0, 2], [5, 0, float("nan")]):
        with pytest.raises(ValueError):
            diagnostics.loss({"x": [5, 0, 2]}, {"x": curve}, {"x": 1.0})


def test_compare_only_on_matched_population_and_withhold_any_missing_curve():
    rows = [
        {
            "system": s,
            "event": e,
            "policy": policy,
            "validation_nmse": q,
            "model": "x",
            "grade": "supported",
            "fit_nmse": 0.1,
            "supported": True,
            "fallback": False,
        }
        for e in ("a", "b")
        for s, policy, q in [("one", "p", 4), ("two", "p", 8), ("one", "q", 2)]
    ]
    table = diagnostics.estimates(rows, 2)
    assert table["p"]["mean"] == 6.0
    assert diagnostics.contrast(table, "p", "q")["reduction"] == 2.0
    with pytest.raises(ValueError, match="Incomplete"):
        diagnostics.estimates(rows[1:], 2)
    with pytest.raises(ValueError, match="Duplicated"):
        diagnostics.estimates(rows + rows, 2)


def test_independent_coordinate_uses_forcing_knots_hidden_start_and_scales():
    # dy/ds = z, dz/ds = u, with y(0)=0 and z(0)=2. The input is u(s)=s.
    model = {
        "hidden": ["stock"],
        "flows": [
            {"effects": ["+y1"], "shape": "level", "factors": ["z1"]},
            {"effects": ["+z1"], "shape": "level", "factors": ["u1"]},
        ],
    }
    record = {"option": {"model": model}, "result": {"theta": [1.0, 1.0, 2.0]}}
    q = {
        "time": [1.0, 1.2, 3.0],
        "inputs": {"load": [0, 0.5, 5.0]},
        "initial": {"output": 0.0},
        "auxiliaries": {},
        "covariates": {},
    }
    settings = {"duration": 2.0, "scale": {"output": 8.0, "load": 5.0}}
    trace = reintegrate.predict({"y1": "output", "u1": "load"}, settings, record, q)
    assert trace["output"] == pytest.approx(
        [8 * (2 * x + x**3 / 6) for x in (0, 0.1, 1.0)]
    )
    with pytest.raises(ValueError):
        reintegrate.unpack(model, [1.0, 2.0], 1)


def test_nonlinear_limits():
    f = reintegrate.factor
    assert f("sat", -2.0, 2) == -0.5
    assert f("sin", math.pi, 2.0) == pytest.approx(1)
    assert f("hill", -4.0, 2.0) + f("inhibit", -4.0, 2.0) == pytest.approx(1)
    assert f("log", 0.0, 1) == 0
    with pytest.raises(ValueError):
        f("made_up", 0.0, 1.0)


def test_opportunity_is_per_structure_and_retains_a_lost_pass():
    first = {
        "system": "s",
        "arm": "X",
        "start": 0,
        "structure": "g",
        "missing": "",
        "exact_match_excluded": True,
        "first_grade": "supported",
        "returned_grade": "unresolved",
    }
    second = dict(first, start=1, first_grade="ineligible")
    other = dict(
        first,
        structure="h",
        first_grade="conflicting",
        returned_grade="supported",
        exact_match_excluded=False,
    )
    result = diagnostics.opportunities([first, second, other])
    assert result["graphs"] == 2
    assert result["witness"] == 2
    assert result["both"] == 1
    assert result["original_pass"] == result["original_pass_and_excluded"] == 1
    assert result["original_pass_and_screened_in"] == 0
    assert result["recovered_only"] == result["lost_without_retention"] == 1
    assert result["pass_at_either"] == 2
    with pytest.raises(ValueError, match="Repeated"):
        diagnostics.opportunities([first, first])
    with pytest.raises(ValueError, match="varied"):
        diagnostics.opportunities([first, dict(second, missing="inconsistent")])
    with pytest.raises(ValueError, match="one construction"):
        diagnostics.opportunities([first, dict(other, arm="Y")])
