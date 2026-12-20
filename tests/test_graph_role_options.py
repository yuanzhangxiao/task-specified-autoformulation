"""An unresolved path source may have a common graph without a unique meaning."""

from copy import deepcopy

import pytest

from scripts.graph_choice import role_options as roles

PROMPT = """The primary objective is to recover the following task-required mechanisms:
- a causal pathway through which excitation timing and excitation \
amplitude contribute to the observed bulk deflection.
- a delayed external pathway through which relaxation contributes to the stored energy.

Target channels:
- zeta(t): primary nonnegative target representing bulk deflection [unit: meter]
- rho(t): stored energy [unit: joule]
Supplied auxiliaries:
- none
Declared external inputs:
- driver2(t): relaxation rate [unit: Hz]
- driver1(t): stimulation rate [unit: Hz]
Use these supplied inputs in continuous-time equations.
"""


def fixture():
    return [
        {
            "trajectory_id": "train_x",
            "inputs": {"driver1": [], "driver2": []},
            "targets": {"zeta": [], "rho": []},
            "auxiliaries": {},
            "covariates": {},
        }
    ]


def test_all_readings_without_rewriting_a_second_binding():
    rows = fixture()
    before = deepcopy(rows)
    result = roles.hypotheses(PROMPT, rows)
    assert before == rows
    assert result["binding"]["semantic_status"] == "unresolved"
    assert [i["driver"] for i in result["binding"]["interpretations"]] == [
        "driver1",
        "driver2",
    ]
    assert result["domains"]["zeta"] == "nonnegative"
    for k in rows[0]["inputs"]:
        assert [[k, "zeta", "path"]] in result["obligations"]
    assert [["driver2", "rho", "delayed_path"]] in result["obligations"]
    rows[0]["inputs"] = dict(reversed(list(rows[0]["inputs"].items())))
    assert roles.hypotheses(PROMPT, rows) == result


@pytest.mark.parametrize(
    "a,b",
    [
        ("excitation timing and excitation amplitude", "driver1(t)"),
        ("excitation timing and excitation amplitude", "foo(t) and unknown input"),
        ("excitation timing and excitation amplitude", "latent command state"),
        ("excitation timing and excitation amplitude", "not the command"),
        ("excitation timing and excitation amplitude", "only the input"),
        ("excitation timing and excitation amplitude", "unobserved drive"),
        ("observed bulk deflection", "unlisted deflection"),
        ("contribute to", "cannot contribute to"),
        ("contribute to", "inhibit"),
        ("a causal pathway", "a direct pathway"),
        ("relaxation contributes", "nonexistent(t) contributes"),
        ("Use these", "Do not use driver1(t). Use these"),
        ("Use these", "Never feed an input to the second target. Use these"),
        ("Use these", "Consider these"),
    ],
)
def test_no_correction_of_other_failures(a, b):
    assert a in PROMPT
    with pytest.raises(ValueError):
        roles.hypotheses(PROMPT.replace(a, b), fixture())
    assert roles.proposal(PROMPT.replace(a, b), fixture()) is None


def test_reject_nontraining_rows():
    rows = fixture()
    rows[0]["trajectory_id"] = "val_x"
    with pytest.raises(ValueError):
        roles.hypotheses(PROMPT, rows)
