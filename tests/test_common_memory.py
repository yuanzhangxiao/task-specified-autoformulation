"""Follow public input and output roles without prescribing units or signs."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.signal import lsim

from autoformalism.research import common_construction as search
from autoformalism.research import (
    common_prompt,
    discovery_checks,
    public_signal_equations,
)
from scripts import run_automatic_construction as base
from scripts import run_common_construction as run

PROMPT = """The primary objective is to recover the following task-required mechanism:
- a memory driven by the input contributing to the observed output.

Target channels:
- measured(t): signed target
Supplied auxiliaries:
- none
Declared external inputs:
- forcing(t): external stimulus
Use these supplied inputs in continuous-time equations.
Unobserved initial quantities are shared across runs.
"""


def _rows():
    """A signed, negative response with a common hidden start."""
    rows = []
    t = np.linspace(0, 10, 101)
    for i in range(3):
        u = np.sin(t * (i + 1)) + 0.1 * i
        _, y, _ = lsim(
            (
                np.array([[-1, 1], [0, -0.1]]),
                np.array([[0], [-2]]),
                np.array([[1, 0]]),
                0.0,
            ),
            u,
            t,
            X0=[0.3 * i, 0.2],
        )
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": t.tolist(),
                "targets": {"measured": y.tolist()},
                "inputs": {"forcing": u.tolist()},
                "auxiliaries": {},
                "covariates": {},
            }
        )
    return rows


def test_signed_memory_requires_a_real_intermediate_and_cannot_borrow_direct_gain():
    rows = _rows()
    contract = common_prompt.interpret(PROMPT, rows)
    assert contract["directions"] == []
    assert contract["target_domains"] == {"measured": "unspecified"}
    assert contract["units"] == {"forcing": "", "measured": ""}
    terms = public_signal_equations._grammar(
        "measured", ["forcing"], contract["units"], True
    )
    assert not any(t.kind == "contrast" for t in terms)
    generated = search.generate(contract, rows, 24)
    assert generated["menu"]["compatible_pairs"] == []
    entries = [item["spec"] for item in generated["shortlist"]]
    assert any(s["evidence"].get("memory_drivers") for s in entries)
    for spec in entries:
        (binding,) = spec["evidence"]["assignments"]
        assert binding["memory_states"]
        graph = spec["graph"]
        for state in binding["memory_states"]:
            assert state != "measured"
            assert graph["initializers"][state]["scope"] == "shared_training"
            assert "forcing" in graph["sources"][state]
            assert state in graph["sources"]["measured"]
    spec = next(s for s in entries if s["family"] == "memory_1")
    result = run._compute(spec, contract, rows, base.BUDGET | {"max_evaluations": 6})
    assert result["choice"] == "parent"
    evidence = result["audit"]["features"]["memory_response"]["path_1"]
    assert evidence["resolved"] and evidence["gain"] < 0
    fit = deepcopy(result["fit"])
    fit["parameters"].update(pg0=0.0, pb0=1.0)
    assert not discovery_checks._memory_response(contract, spec, fit, rows)["path_1"][
        "resolved"
    ]
    edges = deepcopy(spec["graph"]["sources"])
    edges["pz0"].remove("forcing")
    assert "forcing" in edges["measured"]
    assert not discovery_checks.structure(contract, spec, edges)["valid"]


def test_role_only_language_requires_an_unambiguous_route_and_shared_preparation():
    rows = _rows()
    with pytest.raises(ValueError, match="preparation"):
        common_prompt.interpret(PROMPT.replace("shared", "different"), rows)
    for row in rows:
        row["inputs"]["other"] = row["inputs"]["forcing"]
    extra = PROMPT.replace("- forcing(t)", "- other(t): second stimulus\n- forcing(t)")
    with pytest.raises(ValueError, match="Ambiguous"):
        common_prompt.interpret(extra, rows)


def test_mechanism_and_pathway_identify_the_same_route_without_changing_the_text():
    text = (
        PROMPT.replace(
            "a memory driven by the input contributing to the observed output",
            "a causal mechanism through which forcing(t) contributes to measured(t)",
        )
        .replace("signed target", "nonnegative target [unit: amount]")
        .replace("external stimulus", "external stimulus [unit: amount/time]")
    )
    a = common_prompt.interpret(text, _rows())
    b = common_prompt.interpret(
        text.replace("causal mechanism", "causal pathway"), _rows()
    )
    assert a["required_paths"] == b["required_paths"]
    assert "causal mechanism" in a["requirements"][0]["text"]


@pytest.mark.parametrize(
    "pattern", ["*alien_device*hard*", "*dalla_man_t2_canonical*hard*"]
)
def test_unsupported_feedback_or_unobserved_endpoint_cannot_silently_drop(pattern):
    (packet,) = list(base.PUBLIC.glob(pattern))
    with pytest.raises(ValueError):
        common_prompt.interpret(
            (packet / "proposer_prompt.txt").read_text(), base.events(packet, "train")
        )
