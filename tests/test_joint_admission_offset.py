"""A constant can cure some quadratic boundaries and cannot cure others."""

from fractions import Fraction as Q

import pytest

from scripts.joint_admission.offset import gap, simple_sink, slope


def test_bounds():
    for matrix, expected in [
        ([[0, 0], [0, -1]], None),
        ([[1, 1], [1, 0]], None),
        ([[0, 0], [0, 0]], 0),
        ([[0, 1], [1, 3]], Q(1, 3)),
        ([[0, 1, 2], [1, 1, 2], [2, 2, 4]], 1),
        ([[0, 1, 3], [1, 1, 2], [3, 2, 4]], None),
    ]:
        r = gap({"axes": ["1", "a", "b"][: len(matrix)], "matrix": matrix})
        assert (Q(r["exact"]) if r["finite"] else None) == expected
    assert (
        simple_sink(
            {"flows": [{"shape": "level", "factors": ["a"], "effects": ["-a"]}]},
            "a",
            [0.7],
        )
        == 0.7
    )
    assert (
        simple_sink(
            {"flows": [{"shape": "level", "factors": ["a"], "effects": ["+b"]}]},
            "a",
            [1],
        )
        is None
    )


def test_upward_rounding_and_boundary_order():
    d = gap({"axes": ["1", "b"], "matrix": [[0, 1], [1, 3]]})
    assert Q(d["addition_up"]) >= Q(1, 3)
    assert d["at"]["b"] == pytest.approx(-1 / 3)
    for m in ([[0, 1]], [[0, 2], [1, 0]]):
        with pytest.raises(ValueError):
            gap({"axes": ["1", "b"], "matrix": m})

    def source(shape, arguments):
        return slope(
            {"flows": [{"shape": shape, "effects": ["+y"], "factors": arguments}]}, "y"
        )

    assert source("sat", ["y", "x"]) == "zero"
    assert source("inhibit", ["y", "x"]) == "linear"
    assert source("inhibit", ["x"]) == "constant"
    assert source("hill", ["x"]) == "flat"
