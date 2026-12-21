"""Accept explicit math bindings while keeping possible extra states unresolved."""

import numpy as np
import pytest

from scripts.open_expansion.formula import compile_form
from scripts.open_expansion.notation import read


def test_binding_repair_is_algebraic():
    z = read("curve3(z) = A*z+B*z**3; z=X*Y")
    assert z.mode == "definition"
    assert compile_form(z.text).values(2.0, 3.0, [0.5, 1.0]) == 219.0
    assert read("g(T)=cos(T);g(X-Y)").mode == "definition"
    assert read("f1(T)=sin(X)*Y").text == "sin(X)*Y"
    assert read("f(T)=A*X+B*Y; f(T)").mode == "definition"
    assert read("sin(3*X)").mode == "original"
    assert compile_form(read("h(t,u)=t**u; h(X+Y,2)").text).values(2.0, 3.0) == 25.0
    assert compile_form(read("h(t)=t+Y; h(X)").text).values(2.0, 3.0) == 5.0


def test_parameters_only_when_assumed():
    with pytest.raises(ValueError):
        read("D*cos(X)+C*Y")
    alt = read("D*cos(X)+C*Y", free_capitals=True)
    assert alt.mode == "coefficient_assumption"
    assert compile_form(alt.text).values(0.0, 0.5, [0.1, 0.2]) == pytest.approx(0.2)
    alt = read("g(z)=P*exp(-z**2); g(X+Y)", free_capitals=True)
    assert compile_form(alt.text).values(0.5, 0.2, [0.1]) == pytest.approx(
        0.1 * np.exp(-0.49)
    )


@pytest.mark.parametrize(
    "value",
    [
        "f(x)=x+Y",
        "g(t)=t; g(g(X))",
        "h(z)=z; other(X)",
        "g(t)=X+Y; g(T/2)",
        "g(t)=__import__('os');g(X)",
        "h(t)=t[0];h(X)",
        "sin(T)=T; sin(X)",
        "X+Z+P+Q+R",
        "h(A)=X;h(Y)",
        "f(T)=f(T); f(X)",
        "h(t)=t; t=bad(X)",
        "h(t)=t; t=X; something",
        "x.__dict__",
        "x[0]",
        "m(X)=Z; m(bad(X))",
        "h(t)=unknown(t); h(X)",
        "a(X) = hidden_state+Y",
    ],
)
def test_bad_readings(value):
    with pytest.raises(ValueError):
        read(value, free_capitals=True)


def test_replay_preserves_original_structure_and_caps(monkeypatch):
    from scripts.open_expansion import notation_replay

    seen = []

    def fit_stub(train, method, forms):
        seen.append((method, forms))
        return {"winner": forms}

    monkeypatch.setattr(notation_replay.search.Training, "make", lambda _: None)
    monkeypatch.setattr(notation_replay.search, "run_block", fit_stub)
    row = {
        "extra": {"call": {"forms": []}},
        "decisions": {"0": {"call": {"forms": ["D*X", "F(t)=sin(X)", "newfn(Y)"]}}},
    }
    out = notation_replay._rerun(row)
    assert len(seen) == 4
    assert out["0"]["definition"]["20b"]["winner"] == ["D*X", "sin(X)", "newfn(Y)"]
    assert out["0"]["coefficient_assumption"]["20b"]["winner"] == [
        "A*X",
        "sin(X)",
        "newfn(Y)",
    ]
    assert row["decisions"]["0"]["call"]["forms"][0] == "D*X"
