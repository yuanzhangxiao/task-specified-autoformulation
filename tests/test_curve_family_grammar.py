"""Translation into analytic ODE terms has a closed, bounded syntax."""

import math

import pytest

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate
from scripts.curve_families import grammar as g


@pytest.mark.parametrize(
    "form",
    [
        "__import__('os')",
        "X(t)",
        "X.real",
        "X**Y",
        "x",
        "Y",
        "X*unknown",
        "X/(1-Y)",
        "X**8",
        "X**-2",
        "sin(X,Y)",
        "X - T",
        "exp(exp(exp(X)))",
        "X-1e3",
        "log(X)",
        "X+[]",
        "X*3.5",
        "X+X+" + "X+" * 100 + "Y",
        "X#note",
        "X+X+X+X+X+X+X+X+X+X",
        None,
    ],
)
def test_reject(form):
    with pytest.raises(ValueError):
        g.compile_shape(form)


def test_composition_is_centered_and_restricted():
    ca = pytest.importorskip("casadi")
    for form, expected in [
        ("exp(-X**2)", math.exp(-0.25) - 1),
        ("sin(X)*tanh(Y)", math.sin(0.5) * math.tanh(-0.25)),
        ("X/(1+Y**2)", 0.5 / 1.0625),
        ("sigmoid(X)", 1 / (1 + math.exp(-0.5)) - 0.5),
    ]:
        node = g.compile_shape(form)
        parsed = RestrictedParser().parse(
            g.bind(node, 1, "sensor1", "sensor2"), location="test"
        )
        v = _translate(ca, parsed, {"sensor1": 0.5, "sensor2": -0.25})
        assert float(v) == pytest.approx(expected)
        assert _translate(ca, parsed, {"sensor1": 0, "sensor2": 0}) == pytest.approx(0)
    with pytest.raises(ValueError, match="range"):
        g.bind(g.compile_shape("exp(X**2)"), 3, "u")
    with pytest.raises(ValueError):
        g.bind(g.compile_shape("X"), 100, "u")


def test_slots_are_independent_and_never_invent_missing_fields():
    forms, log = g.read({"first": "sin(X*Y)", "second": "sin(Y*X)", "third": "X/Y"})
    assert forms == ["sin(X*Y)"]
    assert "Repeated" in log["second"] and "Denominator" in log["third"]
    with pytest.raises(ValueError):
        g.read({"first": "sin(X)"})
