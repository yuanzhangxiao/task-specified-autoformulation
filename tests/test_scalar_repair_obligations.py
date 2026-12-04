"""Public declarations, candidate ownership, and uncertainty in scalar repair."""

import pytest

from autoformalism.judging.hybrid import extract_public_requirements
from autoformalism.research.scalar_repair_obligations import (
    mechanism_status,
    public_obligations,
)

HEADER = "The primary objective is to recover the following task-required mechanisms:"


def prompt(block):
    return "\n".join(
        [
            "A. Task specification",
            "A scalar system.",
            HEADER,
            block,
            "",
            "B. Available data",
            "- measured data must never become mechanism clauses",
        ]
    )


def test_literal_public_clauses_reuse_original_registry_ids():
    text = prompt("- A mixed role with X, Y and Z.\n- A separate role.")
    result = public_obligations(text)
    assert result["status"] == "parsed"
    assert result["requirements"] == [
        {"id": r.requirement_id, "text": r.text + "."}
        for r in extract_public_requirements(text).requirements
    ]
    assert len(result["requirements"]) == 2
    assert result["requirements"][0]["text"] == "A mixed role with X, Y and Z."
    receipt = mechanism_status(result, component_ids=["X", "Y", "Z", "A mixed role"])
    assert receipt["status"] == "unresolved"
    assert receipt["reason"] == "missing_role_declarations"
    assert not receipt["scientifically_certified"]
    assert all(row["declared_roles"] == {} for row in receipt["requirements"])


@pytest.mark.parametrize(
    "text",
    [
        "A task with no public mechanism list.",
        prompt("Infer the underlying dynamics."),
        prompt("- one.\n  continuation on a second line"),
        prompt("- one.\n\n- two."),
        prompt("- one.\n- one."),
        prompt("- ."),
        prompt("- one.").replace("A. Task specification", "B. Available data"),
        prompt("- one.")
        .replace(HEADER, "")
        .replace("B. Available data", "B. Available data\n" + HEADER),
    ],
)
def test_unparsed_text_never_vacuously_passes(text):
    result = public_obligations(text)
    assert result["status"] == "unparsed" and result["requirements"] == []
    receipt = mechanism_status(result)
    assert receipt["reason"] == "unparsed_requirements"
    assert not receipt["scientifically_certified"]


def test_explicit_component_ownership_is_evidence_of_a_claim():
    result = public_obligations(prompt("- A delayed influence and a loss process."))
    key = result["requirements"][0]["id"]
    receipt = mechanism_status(
        result,
        component_ids=["process:P", "term:1", "term:2"],
        owners={key: {"delay": ["process:P", "term:1"], "loss": ["term:2"]}},
    )
    assert receipt["requirements"][0]["declared_roles"] == {
        "delay": ["process:P", "term:1"],
        "loss": ["term:2"],
    }
    assert receipt["reason"] == "declared_roles_unverified"
    assert receipt["status"] == "unresolved" and not receipt["scientifically_certified"]


def test_invalid_ownership_rejected():
    result = public_obligations(prompt("- A required role."))
    key = result["requirements"][0]["id"]
    for owners in (
        {"invented_requirement": {"role": ["term"]}},
        {key: {"role": []}},
        {key: {"role": ["undeclared"]}},
        {key: {"role": ["term", "term"]}},
        {key: {"role": "term"}},
        {key: {"": ["term"]}},
    ):
        with pytest.raises(ValueError):
            mechanism_status(result, component_ids=["term"], owners=owners)


def test_public_cstr_wording_keeps_distinction_as_one_composite_clause():
    clause = (
        "a reactor-temperature balance that distinguishes feed transport, reaction "
        "heat generation, and heat exchange with the jacket."
    )
    text = prompt(f"- {clause}").replace("mechanisms:", "mechanism:")
    result = public_obligations(text)
    assert len(result["requirements"]) == 1
    assert result["requirements"][0]["text"] == clause
    assert mechanism_status(result)["reason"] == "missing_role_declarations"
