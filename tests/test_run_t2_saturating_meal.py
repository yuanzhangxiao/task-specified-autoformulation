"""The automatic revision uses only the nominated arm and four selection events."""

import pytest

from scripts import run_t2_saturating_meal as trial


def table():
    linear = {
        "qualified": False,
        "joint_pass": 1,
        "full_nmse": 0.15,
        "insulin_nmse": 0.21,
    }
    return {
        "linear": linear,
        "saturate_meal": linear | {"insulin_nmse": 0.13},
        "saturate_glucose": linear | {"insulin_nmse": 0.10, "full_nmse": 0.09},
    }


def test_automatic_advancement_is_limited_to_the_fit_nomination():
    s = table()
    assert trial.choose("retain_linear", s)[0] == "linear"
    assert trial.choose("saturate_meal", s)[0] == "saturate_meal"
    with pytest.raises(ValueError, match="Unregistered"):
        trial.choose("unknown", s)


@pytest.mark.parametrize(
    "loss", [{"full_nmse": 0.16}, {"insulin_nmse": 0.21}, {"joint_pass": 0}]
)
def test_incumbent_wins_ties_and_guardrail_violations(loss):
    s = table()
    s["saturate_meal"].update(loss)
    assert trial.choose("saturate_meal", s)[0] == "linear"


def test_cannot_lose_a_previously_qualified_model():
    s = table()
    s["linear"]["qualified"] = True
    assert trial.choose("saturate_glucose", s)[0] == "linear"
