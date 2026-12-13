"""Exercise interpretation without a provider or release-specific aliases."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import common_construction, discovery_checks
from autoformalism.research import public_interpretation as language
from scripts import check_single_path_control as control
from scripts import run_common_construction as run

PROMPT = """The primary objective is to recover the following task-required mechanisms:
- a causal mechanism through which input timing contributes to the observed target.
- a delayed regulator-dependent removal pathway associated with r(t) and loss L(t).

Target channels:
- y(t): primary nonnegative stored-quantity target
- r(t): regulatory target quantity
Supplied auxiliaries:
- base(t): supplied baseline removal
Declared external inputs:
- force(t): external input
Use these supplied inputs in continuous-time equations.
"""

ANSWER = {
    "initialization": "causal",
    "inputs": {"force": "required"},
    "m1": {
        "kind": "path",
        "driver": "force",
        "endpoint": "y",
        "stock": "none",
        "baseline": "none",
    },
    "m2": {
        "kind": "delayed_removal",
        "driver": "r",
        "stock": "y",
        "endpoint": "latent",
        "baseline": "base",
    },
}


def _rows():
    rows = []
    time = np.linspace(0, 10, 101)
    for i in (1, 2, 3):
        y = 3 + np.sin(time * i) * 0.01
        rows.append(
            {
                "time": time.tolist(),
                "inputs": {"force": (1 + np.cos(i * time)).tolist()},
                "targets": {"y": y.tolist(), "r": (y + np.sin(time)).tolist()},
                "auxiliaries": {"base": (y / 10).tolist()},
                "covariates": {},
                "trajectory_id": f"train_{i}",
            }
        )
    return rows


def test_unique_prompt_and_training_channel_roles_only():
    rows = _rows()
    packet = language.request(PROMPT, rows)
    rows[0]["targets"]["y"][0] += 20
    assert language.request(PROMPT, rows[::-1]) == packet
    assert "train_1" not in str(packet)
    rows[0]["trajectory_id"] = "val_0"
    with pytest.raises(ValueError, match="training"):
        language.request(PROMPT, rows)


def test_single_path_control_requires_unique_roles_and_supported_relation():
    rows = _rows()
    assert not control.enumerate_paths(PROMPT, rows)
    for row in rows:
        row["targets"].pop("r")
    prompt = "\n".join(line for line in PROMPT.splitlines() if "r(t)" not in line)
    (plain,) = control.enumerate_paths(prompt, rows)
    assert plain["required_paths"][0]["kind"] == "path"
    memory = prompt.replace("input timing", "input memory")
    (delayed,) = control.enumerate_paths(memory, rows)
    assert delayed["required_paths"][0]["kind"] == "delayed_path"
    feedback = memory.replace("input memory", "input memory and nonlinear feedback")
    assert not control.enumerate_paths(feedback, rows)
    for row in rows:
        row["inputs"]["other"] = row["inputs"]["force"]
    assert not control.enumerate_paths(prompt, rows)


@pytest.mark.parametrize(
    "change",
    [
        {"driver": "y"},
        {"driver": "v"},
        {"endpoint": "r"},
        {"baseline": "none"},
        {"kind": "path"},
        {"stock": "r"},
        {"extra": "x"},
        {"driver": "x+1"},
    ],
)
def test_role_conflicts_and_untrusted_symbols(change):
    answer = deepcopy(ANSWER)
    answer["m2"].update(change)
    with pytest.raises(ValueError):
        language.compile_reply(PROMPT, _rows(), answer)


def test_algebraic_loss_has_delayed_driver_and_reduces_stock():
    rows = _rows()
    contract = language.compile_reply(PROMPT, rows, ANSWER)
    assert contract["removal"]["name"] == "L"
    assert set(contract["units"].values()) == {""}
    pool = common_construction.generate(contract, rows, 3)
    assert pool["shortlist"]
    spec = pool["shortlist"][0]["spec"]
    graph = spec["graph"]
    assert graph["variable_types"]["L"] == "algebraic"
    assert "L" in graph["sources"]["y"] and "base" in graph["sources"]["L"]
    assert "L" not in graph["initializers"]
    missing = graph["sources"] | {"L": ["base"]}
    assert not discovery_checks.structure(contract, spec, missing)["valid"]
    result = run._compute(
        spec, contract, rows, run.base.BUDGET | {"max_evaluations": 6}
    )
    assert result["fit"]["status"] == "fitted"
    assert result["initial"]["features"]["memory_response"]["path_2"]["scaled_gain"] < 0


def test_feedback_must_not_be_approved_as_memory_alone():
    prompt = PROMPT.replace("input timing", "nonlinear feedback and input timing")
    with pytest.raises(ValueError, match="feedback mismatch"):
        language.compile_reply(prompt, _rows(), ANSWER)
    new = ANSWER | {"m1": ANSWER["m1"] | {"kind": "nonlinear_feedback_memory"}}
    with pytest.raises(language.Unsupported):
        language.compile_reply(prompt, _rows(), new)


def test_isolation_requires_consistent_mapping():
    text = """A disconnected system. Local level `h` has initial value and a
threshold `c`, local inflow `u` and area `a`. No transfer from the other input."""
    rows = [
        {
            "trajectory_id": "train_0",
            "inputs": {"v": [], "u": []},
            "targets": {"h": []},
            "auxiliaries": {},
            "covariates": {"c": 1, "a": 2},
        }
    ]
    answer = {
        "inputs": {"u": "required", "v": "forbidden"},
        "initialization": "observed",
        "m1": {
            "kind": "isolated_storage",
            "driver": "u",
            "endpoint": "h",
            "area": "a",
            "threshold": "c",
            "stock": "none",
            "baseline": "none",
        },
    }
    role = language.compile_reply(text, rows, answer)
    assert role["isolated_store"]["inflow"] == "u"
    assert role["required_inputs"] == ["u"]
    answer["inputs"]["v"] = "required"
    with pytest.raises(ValueError, match="isolation"):
        language.compile_reply(text, rows, answer)


def test_unsigned_path_can_be_admitted_without_memory():
    signal = np.linspace(0, 1, 100)
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "inputs": {"force": (i * signal).tolist()},
            "time": signal.tolist(),
            "targets": {"y": (0.5 * i * signal**2).tolist()},
            "auxiliaries": {},
            "covariates": {},
        }
        for i in [1, 2]
    ]
    text = """The primary objective is to recover the following task-required mechanism:
- a causal connection from the input to the observed output.

Target channels:
- y(t): output
Supplied auxiliaries:
- none
Declared external inputs:
- force(t): external
Use these supplied inputs in continuous-time equations.
"""
    answer = {k: v for k, v in ANSWER.items() if k != "m2"}
    contract = language.compile_reply(text, rows, answer)
    model = {
        "graph": {
            "sources": {"y": ["force"]},
            "variable_types": {"y": "differential"},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "formula": {
            "equations": {"y": "k*force"},
            "parameters": {"k": 1.0},
            "initializers": {},
        },
        "evidence": {"assignments": []},
    }
    assessment = run._compute(
        model, contract, rows, run.base.BUDGET | {"max_evaluations": 8}
    )
    assert assessment["choice"] == "parent"


def test_unsupported_and_unanswered_not_interpreted_as_qualifying():
    from scripts.public_interpretation import _fallback

    matches = run.releases()
    label, _release = next(
        (k, v) for k, v in matches.items() if "alien_device" in v and "_hard_" in v
    )

    def plan():
        return {
            "releases": matches,
            "abstentions": {
                label: {"prompt": "p", "training": "t", "reason": "cannot parse"}
            },
        }

    index = {"tasks": {label: {"interpretation": "p00"}}}
    settings, train = _fallback(plan(), {}, index, {})
    assert not train and settings["abstentions"][label]["stage"] == "interpretation"
    reply = {
        "initialization": "common_hidden",
        "inputs": {"u01": "required"},
        "m1": {
            "endpoint": "v01",
            "driver": "u01",
            "kind": "nonlinear_feedback_memory",
            "stock": "none",
            "baseline": "none",
        },
    }
    settings, train = _fallback(plan(), {}, index, {"p00": reply})
    assert not train and settings["abstentions"][label]["stage"] == "unsupported"


def test_expansion_control_respects_a_single_nomination_and_abstention():
    from scripts.public_expansion import select

    def arm(score, reasons=()):
        return {"audit": {"nmse": score, "reasons": list(reasons)}}

    choices = {
        "a": {"kind": "sin", "source": "q"},
        "b": {"kind": "tanh", "source": "u"},
    }
    arms = {
        "original": arm(1),
        "refit": arm(0.9),
        "a": arm(0.4),
        "b": arm(0.3, ["domain"]),
    }
    assert select(arms, choices, choices["a"])["single"] == "a"
    result = select(arms, choices, choices["b"])
    assert result["single"] == "refit" and result["grid"] == "a"
    assert (
        select(arms, choices, {"kind": "none", "source": "q"})["single"] == "original"
    )
    assert select(arms | {"a": arm(0.86)}, choices, choices["a"])["single"] == "refit"
