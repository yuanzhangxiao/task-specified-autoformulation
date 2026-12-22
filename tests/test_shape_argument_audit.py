"""Check that the exported model really uses the operation the LLM gave."""

from dataclasses import asdict

import pytest

from scripts.shape_arguments import audit, panel, screen


def test_identity_of_latent_operation_and_fitted_slots():
    slot = {"template": screen.PRODUCT, "proposal": "sin(T)", "family": "sin((A*X*Y))"}
    offers = [slot] * 6
    term = {**slot, "arguments": ["p", "q"], "source": "expansion", "evaluations": 10}
    audit.check_terms({"terms": [term]}, offers, ("p", "q"))
    with pytest.raises(ValueError, match="outside"):
        audit.check_terms(
            {"terms": [term | {"family": "sin((A*X+B*Y))"}]}, offers, ("p", "q")
        )
    with pytest.raises(ValueError, match="argument changed"):
        audit.check_terms(
            {"terms": [term]}, [slot | {"proposal": "cos(T)"}] * 6, ("p", "q")
        )
    with pytest.raises(ValueError, match="Budget"):
        audit.check_terms({"terms": [term]}, offers[:5], ("p", "q"))


def test_formula_for_every_synthetic_law():
    for law in panel.draw():
        audit.check_law(
            {
                "law": asdict(law),
                "parameters": law.parameters(),
                "expression": law.form(),
            }
        )
    with pytest.raises(AssertionError):
        audit.check_law({"law": asdict(law), "parameters": [], "expression": "X+Y"})
