"""A finite quadrature answer can still have a pole inside an interval."""

import pytest

from scripts.open_expansion import design, domain


def _check(text, events, parameter=None):
    names = ("left", "right")
    rows = [
        {"time": list(range(len(u))), "inputs": {"left": u, "right": [1.0] * len(u)}}
        for u in events
    ]
    d = design.build(
        rows, names, {k: {"scale": 1.0, "center": 0.0} for k in names}, 0.4, 1.0
    )
    term = {
        "family": text,
        "arguments": names,
        "scales": [1.0, 1.0],
        "theta": [] if parameter is None else [parameter],
    }
    return domain.bracket(d, term)


def test_zero_between_nodes_and_multiple_knots():
    v = _check("Y/(X-A)", [[-1.0, -0.6, -0.2], [-0.5, -0.4, 1.0, -1.0]], 0.04)
    assert v["left"] < 0 < v["right"]
    assert (v["event"], v["interval"], v["intervals"]) == (1, 1, 2)
    assert _check("sin(Y/(1+A*X**2))", [[-1.0, 0.0, 1.0]], -3.0)["intervals"] == 2
    assert _check("tan(A*X)", [[0.0, 1.0]], 3.0) is not None
    assert _check("Y/X", [[0.0, 1.0]])["left"] == 0.0


def test_no_cross_schedule_artifact_and_no_blocking_new_operators():
    assert _check("Y/X", [[-1.0, -0.2], [1.0, 0.1]]) is None
    assert _check("Y/(1+A*X**2)", [[-1.0, 0.0, 1.0]], 1.0) is None
    assert _check("asinh(X+Y)", [[-1.0, 1.0]]) is None
    assert _check("X/3", [[-1.0, 1.0]]) is None
    with pytest.raises(ValueError):
        _check("fake(X)", [[1.0, 2.0]])
