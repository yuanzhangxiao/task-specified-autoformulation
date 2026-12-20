"""Interpret mathematical clauses while leaving scientific uncertainty intact."""

import pytest

from scripts.automatic_graphs import contract

BAL = "Balance of internal production, exchange and inflow."
NONLINEAR = "Input memory, sustained coupling and nonlinear feedback to the output."


def public(clause=BAL, more="", x="level", u="force"):
    text = f"""Required mechanisms:
- {clause}

Target channels:
- {x}(t): observed output
Declared external inputs:
- {u}(t): supplied
Supplied auxiliaries:
- none
Use a common hidden start, measured initial target and piecewise-linear inputs.
{more}
"""
    data = [
        {"targets": {x: []}, "inputs": {u: []}, "covariates": {}, "auxiliaries": {}}
    ]
    return text, data


def test_inference_uses_only_requested_phenomena_and_declared_roles():
    for c, mode in [(BAL, "balance"), (NONLINEAR, "feedback")]:
        text, rows = public(c, u="random_Name", x="abc")
        p = contract.read(text, rows)
        assert p["family"] == mode
        assert p["target"] == "abc"
        assert p["drivers"] == ["random_Name"]
        rows[0]["targets"]["abc"] = [float("inf")]
        assert p == contract.read(text, rows)
    text, rows = public("Budget with transport.\n- Production and reciprocal transfer.")
    assert contract.read(text, rows)["family"] == "balance"
    with pytest.raises(ValueError, match="channel"):
        contract.read(text.replace("level(t)", "missing(t)"), rows)


@pytest.mark.parametrize(
    "clause",
    [
        "A linear balance of transport, source and exchange.",
        "A balance without external transport or exchange.",
        BAL + "\n- Require an extra clock.",
        BAL + "\n- Coupling must be negative.",
        BAL + " Exactly 3 states.",
        BAL + " " + NONLINEAR,
        "Nonlinear feedback with input memory.",
        "An output and a persistent coupling.",
    ],
)
def test_unsuitable_contracts_are_not_certified(clause):
    assert contract.screen(*public(clause))["contract"] is None


def test_no_lax_route_if_ban_or_initialization_changes():
    assert (
        contract.screen(*public(more="force cannot affect level."))["contract"] is None
    )
    text, rows = public()
    assert contract.screen(text.replace("common", "variable"), rows)["contract"] is None
    assert (
        contract.screen(text.replace("observed", "nonnegative"), rows)["contract"]
        is None
    )
    assert (
        contract.screen(text.replace("Required", "Suggested"), rows)["contract"] is None
    )
