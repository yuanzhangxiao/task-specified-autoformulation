"""The runtime may recover use, without specifying a destination or new state."""

from copy import deepcopy

import pytest

from autoformalism.research.constraint_policies import refine

SILENT = {"value": "unspecified", "evidence": "none"}
USE = """The target is Y and the external inputs are knob and dial.
Record each input continuously.
Use these inputs in the model."""


def _case():
    rows = [
        {
            "trajectory_id": "train_a",
            "targets": {"Y": [1]},
            "inputs": {"knob": [1], "dial": [2]},
            "auxiliaries": {},
            "covariates": {},
        }
    ]
    answers = {
        "mechanisms": {"obligations": []},
        "inputs": {
            "knob": {"value": "unspecified", "evidence": "L1"},
            "dial": {"value": "unresolved", "evidence": "L1"},
        },
        "conditions": {
            "hidden_preparation": SILENT,
            "causal_initialization": SILENT,
            "initial_reading": SILENT,
            "nonnegative": {"Y": SILENT},
        },
    }
    previous = {
        "initial": {"inputs": dict.fromkeys(["dial", "knob"], SILENT)},
        "answers": deepcopy(answers),
        "followups": {"inputs.dial": deepcopy(answers["inputs"]["dial"])},
    }
    return rows, answers, previous


@pytest.mark.parametrize("partial", [True, False])
def test_reopen_only_inventory_citations(partial):
    rows, answers, previous = _case()
    citation = {"value": "required", "evidence": "L3"}
    if partial:
        answers["inputs"]["knob"] = citation
    original = deepcopy(answers)
    new, notes = refine(USE, rows, answers, prior=previous)
    assert new["inputs"] == {"dial": citation, "knob": citation}
    assert new["conditions"] == answers["conditions"]
    assert notes and original == answers
    assert refine(USE, rows, new, prior=previous) == (new, [])


@pytest.mark.parametrize(
    "text",
    [
        USE.replace("knob and ", "") + " Record knob separately.",
        USE.replace("Record each input", "Record the instrument"),
        USE.replace("Use these inputs", "Read these inputs"),
        USE + " You may drop one of the inputs.",
        USE + " Use only knob.",
        USE + " Never use dial.",
        USE.replace("Use these", "If possible, use these"),
        USE.replace("Use these", "The other inputs are A and B. Use these"),
    ],
)
def test_no_collective_decision_without_unambiguous_scope(text):
    rows, answers, previous = _case()
    assert refine(text, rows, answers, prior=previous) == (answers, [])


def test_no_overriding_conflicts_or_missing_answers():
    rows, answers, previous = _case()
    assert refine(USE, rows, answers) == (answers, [])
    for claim in (previous["initial"]["inputs"], previous["followups"]):
        name = "dial" if "dial" in claim else "inputs.dial"
        old = claim[name]
        claim[name] = {"value": "forbidden", "evidence": "L1"}
        assert refine(USE, rows, answers, prior=previous) == (answers, [])
        claim[name] = old
    answers["inputs"]["dial"]["evidence"] = "L33"
    with pytest.raises(ValueError):
        refine(USE, rows, answers, prior=previous)


def test_literal_named_measurement_no_scope_creep():
    rows, answers, _ = _case()
    text = USE + " Use the first reading of `Y` for initialization."
    corrected, _ = refine(text, rows, answers)
    assert corrected["conditions"] == answers["conditions"] | {
        "initial_reading": {"value": "explicit", "evidence": "L4"}
    }
    for uncertain in [
        text.replace("`Y`", "`y`"),
        text.replace("`Y`", "`knob`"),
        text + " Do not use that reading.",
    ]:
        assert refine(uncertain, rows, answers) == (answers, [])
    rows[0]["targets"]["Z"] = [1]
    answers["conditions"]["nonnegative"]["Z"] = SILENT
    assert refine(text + " Predict Z.", rows, answers) == (answers, [])
