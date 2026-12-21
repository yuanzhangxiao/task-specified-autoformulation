"""Math extension, validation, domain errors, and no dynamic execution."""

import numpy as np
import pytest

from scripts.open_expansion.formula import DomainError, Unsupported, compile_form


@pytest.mark.parametrize(
    "symbol, fn",
    [
        ("atan", np.arctan),
        ("arctan", np.arctan),
        ("asinh", np.arcsinh),
        ("arcsinh", np.arcsinh),
        ("log1p", np.log1p),
        ("cos", np.cos),
    ],
)
def test_new_functions(symbol, fn):
    x, y = np.array([0.2, 0.45]), np.array([0.5, 0.27])
    shape = compile_form(f"{symbol}(A*X+B*Y)")
    assert shape.parameters == ("A", "B")
    assert not shape.old_operations()
    np.testing.assert_allclose(shape.values(x, y, [1.3, -0.4]), fn(1.3 * x - 0.4 * y))


def test_local_function_powers_and_parameters():
    x = np.linspace(-1, 1, 11)
    form = compile_form("f(T) = (1+T^2)^(-C); f(A*X + B*Y)")
    np.testing.assert_allclose(
        form.values(x, 2 * x, [1, 0.1, 0.47]), (1 + (x + 0.2 * x) ** 2) ** (-0.47)
    )
    assert not form.old_operations()
    assert compile_form("exp(-(A*X+2.1*Y)**2)").old_operations()
    assert compile_form("f(T) = sin(T); f(f(X))").values(0.3, 0.0) == np.sin(
        np.sin(0.3)
    )
    with pytest.raises(Unsupported):
        compile_form("unimplemented(X)")
    with pytest.raises(DomainError):
        compile_form("tanh(log(X))").values(0, 0)
    with pytest.raises(DomainError):
        compile_form("pow(X,0.55)").values(-1, 0)
    with pytest.raises(DomainError):
        compile_form("1/(1-X)").values(1, 0)


@pytest.mark.parametrize(
    "bad",
    [
        "import os",
        "__import__('os')",
        "X.__class__",
        "sin(X, Y)",
        "sin(*X)",
        "sin(x=X)",
        "X.real",
        "X[0]",
        "X<Y",
        "X//Y",
        "Y%X",
        "lambda: X",
        "X or Y",
        "True + X",
        "X+1j",
        "sin(X) # hidden",
        "X+1e200",
        "X+1e999",
        "np.sin(X)",
        "f(T)=T; f(T)",
        "f(T)=X; f(Y)",
        "f(T)=f(T);f(X)",
        "f(T)=T*T; " + "f(" * 11 + "X" + ")" * 11,
        "sin(X);" + "Y" * 550,
        "X+" * 98 + "X",
        "T*X",
        "()",
        "A+1",
        "Y+X+q",
    ],
)
def test_reject_unreviewed_syntax_and_size(bad):
    with pytest.raises(ValueError):
        compile_form(bad)
