"""Untrusted scalar language, graph binding and independent numerical replay."""

import casadi as ca
import numpy as np
import pytest

from scripts.function_arguments import normalize, numerical, symbolic
from scripts.shape_arguments import screen


def _term(op="sigmoid", template="A*X", settings=None):
    return {
        "operation": op,
        "template": template,
        "settings": [1.5] if settings is None else settings,
    }


@pytest.mark.parametrize(
    "text", ["sigmoid", "sigmoid()", " sigmoid ( T ) ", "expit(T)"]
)
def test_spelling(text):
    assert normalize(text) == "sigmoid(T)"


@pytest.mark.parametrize(
    "bad",
    [
        "sigmoid() + T",
        "T+X",
        "T+A",
        "T+Y",
        "T.real",
        "T[0]",
        "T + 1 2",
        "sin(T); f(T)",
        "__import__('math').sin(T)",
        "T # ignore",
        "lambda T: T",
        "gamma(T+3)",
        "sigmoid(T,T)",
        "T" * 513,
        "(" * 220 + "T" + ")" * 220,
        "(" * 28 + "T" + "+1)" * 28,
        "",
        None,
        [],
    ],
)
def test_no_code_unbounded_tree_or_extra_symbol(bad):
    with pytest.raises(ValueError):
        normalize(bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"settings": [True]},
        {"settings": [None]},
        {"settings": ["1.5"]},
        {"settings": [np.nan]},
        {"settings": [np.inf]},
        {"settings": [1.0, 0]},
        {"settings": [8.01]},
        {"settings": (1.5,)},
        {"settings": []},
        {"template": "X.__class__"},
        {"other": 1},
        {"template": "A*X+B*Y"},
        {"operation": "T+C"},
        {"operation": "T*C", "template": screen.INTERACTION, "settings": [1, 2, 3]},
    ],
)
def test_strict_json_and_coefficients(bad):
    numerical(_term(settings=[1]), 0, 0)
    for f in (numerical, symbolic):
        with pytest.raises(ValueError):
            f(_term() | bad, 0.25, 0.0)


@pytest.mark.parametrize(
    "op",
    [
        "1/(1.4-T)",
        "sqrt(1+T)",
        "log(1.4+T)",
        "T**0.5",
        "tan(1.1*T)",
        "hypot(T,T)",
        "atan2(T,T)",
        "atanh(T)",
        "exp(12*T)",
        "exp(exp(10*T))",
    ],
)
def test_reject_hazards_outside_observed_rows(op):
    for f in (symbolic, numerical):
        with pytest.raises(ValueError):
            f(_term(op), 0.1, 0.0)


@pytest.mark.parametrize("kind", [ca.SX, ca.MX])
@pytest.mark.parametrize(
    "op,settings",
    [
        ("T", [1.5, -1.5]),
        ("T/(1+abs(T))", [0.5, 2]),
        ("T**2/(1+T**2)", [3, -5]),
        ("atan2(T,1+T**2)", [3, -1.5]),
        ("exp(-T**2)*cos(T)", [2, -2]),
        ("sigmoid()", [1, 0.5]),
        ("log(1+C*T^2)", [1.5, -3, 2]),
        ("(1+T*T)**(-0.5)", [0.75, 3]),
        ("sin(tanh(C*T))", [1.5, -3, -0.5]),
        ("sinc", [2, -1]),
        ("asinh(T)", [3, 2]),
        ("erfcx(T)", [1.5, 1.5]),
    ],
)
def test_compose_center_and_differentiate_on_box(kind, op, settings):
    term = _term(op, screen.SUM, settings)
    x, y = kind.sym("x"), kind.sym("y")
    expr = symbolic(term, x, y)
    f = ca.Function("test", [x, y], [expr, ca.jacobian(expr, x)])
    u, v = np.meshgrid(np.linspace(-1, 1, 17), np.linspace(-1, 1, 17))
    a, j = f(u.ravel(), v.ravel())
    assert np.isfinite(j.full()).all()
    np.testing.assert_allclose(
        a.full().ravel(), numerical(term, u, v).ravel(), atol=4e-12, rtol=2e-11
    )
    assert float(f(0, 0)[0]) == pytest.approx(0, abs=1e-12)


def test_bounds_of_supplied_coordinates_and_broadcast():
    for z in (1.001, -2, np.nan, np.inf):
        for f in (symbolic, numerical):
            with pytest.raises(ValueError):
                f(_term(), 0, z)
    with pytest.raises(ValueError):
        symbolic(_term(), ca.SX.sym("x", 2), 0)
    with pytest.raises(ValueError):
        numerical(_term(), [1j], [0])
    np.testing.assert_allclose(numerical(_term("T"), 0.5, [0, 1]), [0.75, 0.75])


@pytest.mark.parametrize("op", ["sinc", "sinc(T)**2", "sinc(T)+sin(sinc(T))"])
def test_sinc_removable_singularity_has_a_finite_tangent(op):
    term = _term(op, settings=[1.0])
    x = ca.SX.sym("x")
    v = symbolic(term, x, x)
    f = ca.Function("stable", [x], [v, ca.jacobian(v, x)])
    z = np.array([0.0, 1e-321, 1e-100, 1e-12, -1e-8, 9.99e-4, 1.001e-3])
    value, grad = (w.full().ravel() for w in f(z))
    np.testing.assert_allclose(value, numerical(term, z, z), atol=1e-15)
    assert np.isfinite(grad).all()
    if op == "sinc":
        np.testing.assert_allclose(grad, z * (-1 / 3 + z**2 / 30), atol=2e-12)
        np.testing.assert_allclose(grad[2:5], -z[2:5] / 3, rtol=1e-12)


def test_registered_unary_functions_match_at_interior_and_boundaries():
    """Exercise each numerical operation with an argument inside its domain."""
    from scripts.coupled_revision import operators

    args = dict.fromkeys(("asin", "acos", "atanh", "erfinv"), "0.9*T")
    args.update(
        dict.fromkeys(("acosh", "log", "log1p", "sqrt", "log2", "log10"), "T**2+1.5")
    )
    u, v = np.meshgrid(np.linspace(-1, 1, 31), np.linspace(-1, 1, 31))
    x, y = ca.SX.sym("x"), ca.SX.sym("y")
    for op in sorted(operators._DIRECT.keys() - {"neg"}):
        operation = f"{op}({args.get(op, 'T')})"
        d = _term(operation, screen.SUM, [0.75, -0.25])
        z = symbolic(d, x, y)
        f = ca.Function("check", [x, y], [z, ca.jacobian(z, x)])
        value, grad = f(u.ravel(), v.ravel())
        assert np.isfinite(grad.full()).all()
        np.testing.assert_allclose(
            value.full().ravel(),
            numerical(d, u, v).ravel(),
            atol=4e-12,
            rtol=2e-11,
            err_msg=operation,
        )
