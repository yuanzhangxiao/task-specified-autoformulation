"""The selected equation display uses solver coordinates and resolved changes."""

from __future__ import annotations

from dataclasses import replace

import pytest

from scripts.coupled_revision import equations
from tests.test_coupled_revision_system import term, transport


def test_shared_change_appears_in_both_equations_and_no_new_state():
    law = transport().law
    base = equations.describe(law, {"point": [0.5, 3.0], "terms": []})
    assert not base["edits"]
    assert base["states"] == ["x", "y"]
    assert base["signals"] == ["u"]
    assert all("D1" not in eq for eq in base["dynamics"])
    change = equations.describe(
        law, {"point": [0.6, 3.0, 0.25], "terms": [term("tanh(T)")]}
    )
    assert all("D1" in eq and "0.6" in eq for eq in change["dynamics"])
    assert all("0.95" in eq for eq in change["dynamics"])
    assert "0.25 * ((tanh(T1))" in change["edits"][-1]
    assert change["outputs"] == base["outputs"]


def test_two_edits_at_one_site_have_separate_argument_constants():
    law = transport().law
    model = {
        "point": [0.4, 3.0, -0.25, 0.7],
        "terms": [term(), term("erf(T)") | {"settings": [-0.5]}],
    }
    card = equations.describe(law, model)
    assert all("D1 + D2" in eq for eq in card["dynamics"])
    assert "T2 = (-0.5)*X2" in card["edits"]
    assert "T1 = (1.5)*X1" in card["edits"]
    assert equations._bind("atan2(T, exp(T))", {"T": "T2"}) == "atan2(T2, exp(T2))"
    with pytest.raises(ValueError):
        equations.describe(law, model | {"terms": [term("outside(T)"), term()]})


def test_coordinate_mismatch_is_rejected():
    import casadi as ca

    law = transport().law
    a = law.core.sx_in()
    dx, y, levels = law.core(*a)
    core = ca.Function("wrong", a, [dx, y, levels[::-1]])
    with pytest.raises(ValueError, match="coordinate"):
        equations.describe(replace(law, core=core), {"point": [0.5, 3.0], "terms": []})


def test_negative_constants_and_subtraction_keep_original_grouping():
    import casadi as ca

    a, b, c = (ca.SX.sym(k) for k in "abc")
    assert equations._render(a - (b - c)) == "a - (b - c)"
    assert equations._render((a + b) / (b * c)) == "(a + b) / (b * c)"
    assert equations._render(a * (b / c)) == "a * (b / c)"
    assert equations._render(a - (-2.5)) == "a - (-2.5)"
