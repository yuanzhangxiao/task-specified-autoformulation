"""Shared grammar for deterministic additions and untrusted readout proposals."""

import numpy as np
import pytest

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate
from autoformalism.research.feasible_readout import _ArrayOps
from autoformalism.research.readout_terms import compile_terms


def test_canonical_order_squares_and_denominator_association():
    names = ("Y", "X")
    left = compile_terms(["H*X/(1+Y)", "tanh(H)**2", "(X*Y)**2"], names)
    right = compile_terms(
        ["Y*X*X*Y", "tanh(H)*tanh(H)", " X / (1 + Y) * ( H ) "], names[::-1]
    )
    assert left == right
    assert [a.key for a in left] == ["H*X/(1+Y)", "X*X*Y*Y", "tanh(H)*tanh(H)"]
    assert [a.uses_lag for a in left] == [True, False, True]
    assert left[0].symbols == {"H", "X", "Y"}
    assert compile_terms([a.key for a in left], names) == left


@pytest.mark.parametrize(
    ("text", "fn"),
    [
        ("H", lambda h, x, y: h),
        ("tanh(H*X)", lambda h, x, y: np.tanh(h * x)),
        ("H*X/(1+X)", lambda h, x, y: h * x / (1 + x)),
        ("H/(1+X)*Y/(1+Y)", lambda h, x, y: h * y / ((1 + x) * (1 + y))),
        ("H/(1+X/(1+Y))", lambda h, x, y: h / (1 + x / (1 + y))),
        ("H*log(1+X**2)", lambda h, x, y: h * np.log(1 + x**2)),
        ("tanh(log(1+Y)*H)", lambda h, x, y: np.tanh(np.log(1 + y) * h)),
        ("(H*X)**2", lambda h, x, y: (h * x) ** 2),
        ("H*X*X*Y", lambda h, x, y: h * x * x * y),
    ],
)
def test_columns_match_rendered_equations(text, fn):
    (atom,) = compile_terms([text], ("X", "Y"))
    h = np.linspace(0, 3, 16)
    x = np.linspace(0.2, 0.7, len(h))
    y = h[::-1]
    expected = fn(h, x, y)
    np.testing.assert_allclose(atom.values({"H": h, "X": x, "Y": y}), expected)
    rendered = atom.render(
        {"H": "responseLag", "X": "(originalX/123.4)", "Y": "(rawY/1e-05)"}
    )
    expr = RestrictedParser().parse(rendered, location="check")
    env = {"responseLag": h, "originalX": x * 123.4, "rawY": y * 1e-5}
    np.testing.assert_allclose(_translate(_ArrayOps, expr, env), expected)
    assert np.all(atom.values({"H": h + 0.5, "X": x, "Y": y}) >= expected - 1e-12)


def test_safe_substitution_does_not_replace_prefixes_or_replaced_names():
    (atom,) = compile_terms(["H*H2*H2a"], ("H2", "H2a"))
    assert atom.render({"H": "H2", "H2": "HH", "H2a": "(HHH/10)"}) == "H2*HH*(HHH/10)"


@pytest.mark.parametrize(
    "terms",
    [
        None,
        "H",
        (),
        [],
        [None],
        [1],
        [True],
        [""],
        ["\0H"],
        ["#comment\nH"],
        ["X"],
        ["X", "Y"],
        ["X", "Y", "H", "H*Y"],
        ["H*X", "X*(H)"],
        ["H*H", "H**2"],
        ["H/(1+X)*Y", "H*Y/(1+X)"],
        ["H*Z"],
        ["H( t )"],
        ["H(...)"],
        ["H+X"],
        ["1+H"],
        ["H**1"],
        ["H**3"],
        ["H**2.0"],
        ["H**0b10"],
        ["H+1"],
        ["1"],
        ["0"],
        ["H*1"],
        ["H*True"],
        ["H/2"],
        ["H/X"],
        ["H/(X+1)"],
        ["H/(1+H)"],
        ["X/(1+log(1+H))"],
        ["H/(1+tanh(X*H))"],
        ["log(H)"],
        ["tanh(1+X)"],
        ["log(1+X+H)"],
        ["log(1*H)"],
        ["log(1+H,X)"],
        ["sqrt(H)"],
        ["abs(H)"],
        ["tanh(log(1+tanh(H)))"],
        ["__import__('os')"],
        ["H.__class__"],
        ["H()"],
        ["H[0]"],
        ["(lambda:H)()"],
        ["H # explanatory note"],
        ["H;H"],
        ["\u210d"],
        ["H" + " " * 128],
        ["H*X*X*Y*Y"],
        ["((H**2)**2)**2"],
        ["H/(1+X*Y*X*Y)"],
    ],
)
def test_rejects_unsafe_unsupported_and_redundant_terms(terms):
    with pytest.raises(ValueError):
        compile_terms(terms, ("X", "Y"))


@pytest.mark.parametrize(
    "names",
    [None, ["X"], ("H",), ("X", "X"), ("tanh",), ("True",), ("A+B",), ("A\n",), (1,)],
)
def test_rejects_invalid_or_ambiguous_roles(names):
    with pytest.raises(ValueError):
        compile_terms(["H"], names)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "x+y",
        "H #post",
        "(H/0)",
        "(H/1e20)",
        "(x/-1)",
        "(x/0002)",
        "tanh(H)",
        "abs",
    ],
)
def test_render_cannot_introduce_operators(value):
    (atom,) = compile_terms(["H"], ())
    with pytest.raises(ValueError):
        atom.render({"H": value})
    with pytest.raises(ValueError):
        atom.render({})


@pytest.mark.parametrize(
    "value",
    [[1], [-1, 0], [0, np.nan], [1, np.inf], ["1", "2"], [True, True], [1e300, 1e300]],
)
def test_nonfinite_or_invalid_data_fails_closed(value):
    (atom,) = compile_terms(["H**2*X"], ("X",))
    with pytest.raises(ValueError):
        atom.values({"H": value, "X": np.ones(2)})
    with pytest.raises(ValueError):
        atom.values({"H": [1, 2]})
