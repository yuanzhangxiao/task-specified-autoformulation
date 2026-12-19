"""A generic declaration interface must not discard sentences or guess roles."""

import pytest

from scripts.graph_release.language import Unsupported, interpret
from tests.test_candidate_fitting import _case

PROMPT = (
    "Forecast y. Use measured initial values. "
    "u or d must influence y through memory. v cannot affect y."
)


def test_prompt_alternatives_memory_domain_and_errors():
    _, _, rows = _case()
    c = interpret(PROMPT + " y must be positive. Gaussian SD for y = 0.01.", rows)
    assert c["required"] == [[("d", "y", "delayed_path"), ("u", "y", "delayed_path")]]
    assert c["domains"] == {"y": "positive"}
    assert c["independent_gaussian_sd"] == {"y": 0.01}
    assert ("v", "y", "initial") in c["excluded"]


@pytest.mark.parametrize(
    "text",
    [
        "Predict y. Use measured initial values. Unrecognized scientific requirement.",
        "Predict y. Use measured initial values. r must influence y.",
        "Predict y. y must remain unrestricted.",
        "Forecast y, other. Use the observed initial values.",
        PROMPT + " Gaussian SD for y = 1e500.",
        PROMPT + " Gaussian SD for y = 1. Error bound for y = 2.",
        PROMPT + " v cannot influence y through a hidden state.",
    ],
)
def test_incomplete_contracts_return_explicit_diagnoses(text):
    with pytest.raises(Unsupported):
        interpret(text, _case()[2])


def test_coupled_dag_order_including_inverted_names():
    rows = _case()[2]
    for r in rows:
        r["targets"]["z"] = [1.0] * 4
    p = "Predict y and z. Use observed initial conditions. z must influence y."
    assert interpret(p, rows)["targets"] == ["z", "y"]
    with pytest.raises(Unsupported, match="cyclic"):
        interpret(p + " y must affect z.", rows)
