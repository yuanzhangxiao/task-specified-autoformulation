"""Verify finite menu choices, matched controls and training-only selection."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.signal import lsim

from autoformalism.research import common_prompt
from autoformalism.research import public_family_extension as ext
from autoformalism.research import trajectory_function_fitting as solver

PROMPT = """The primary objective is to recover the following task-required mechanism:
- a memory driven by the input contributing to the observed output.

Target channels:
- signal(t): signed target
Supplied auxiliaries:
- none
Declared external inputs:
- wave(t): external stimulus
Use these supplied inputs in continuous-time equations.
Unobserved initial quantities are shared across runs.
"""
BUDGET = {"starts": 2, "max_evaluations": 80, "wall_seconds": 30, "seed": 10}


@pytest.fixture
def example():
    """A single memory and an omitted sinusoidal contribution."""
    spec = {
        "family": "memory",
        "graph": {
            "sources": {
                "state": ["wave", "state"],
                "signal": ["state", "signal", "wave"],
            },
            "initializers": {
                "state": {"mode": "value", "scope": "shared_training"},
                "signal": {"mode": "observed_initial", "channel": "signal"},
            },
            "variable_types": {"signal": "differential", "state": "differential"},
        },
        "formula": {
            "equations": {"signal": "state-signal+b*wave", "state": "wave-state"},
            "initializers": {"state": "0"},
            "parameters": {"b": 0.2},
        },
        "evidence": {
            "assignments": [{"requirement_id": "path_1", "memory_states": ["state"]}]
        },
    }
    time = np.linspace(0, 10, 121)
    waves = np.array([a * np.sin(time * i) for i, a in enumerate([0.4, 1, 2], 1)])
    rows = []
    for i, wave in enumerate(waves):
        sine = np.sin((wave - waves.mean()) / waves.std())
        _, signal, _ = lsim(
            (
                np.array([[-1.0, 0], [1, -1]]),
                np.array([[1, 0], [0.2, 0.065]]),
                np.array([[0, 1]]),
                np.zeros((1, 2)),
            ),
            np.column_stack([wave, sine]),
            time,
        )
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": time.tolist(),
                "targets": {"signal": signal.tolist()},
                "inputs": {"wave": wave.tolist()},
                "auxiliaries": {},
                "covariates": {},
            }
        )
    return common_prompt.interpret(PROMPT, rows), spec, rows


@pytest.mark.parametrize("kind", ["gaussian", "sin", "tanh"])
def test_nesting_and_strict_grammar(example, kind):
    contract, spec, rows = example
    before = deepcopy(spec)
    packet = ext.request(contract, spec, None, rows)
    assert packet["schema"]["properties"]["source"]["enum"] == ["signal", "wave"]
    reply = {"kind": kind, "source": "wave"}
    child = ext.extend(spec, packet, reply)
    assert spec == before
    assert child["graph"] == spec["graph"]
    assert child["formula"]["parameters"] == {"b": 0.2, "zzShapeGain": 0.0}
    for invalid in (
        reply | {"source": "state"},
        reply | {"source": "wave+signal"},
        reply | {"kind": "sin(signal)"},
        reply | {"new_coefficient": 0.1},
    ):
        with pytest.raises(ValueError):
            ext.extend(spec, packet, invalid)
    parent, fitted = ext._parent(spec, None, rows)
    start = solver._Rollout(child["graph"], child["formula"], ["signal"], 2)
    base = solver._Rollout(parent["graph"], parent["formula"], ["signal"], 2)
    training = solver._rows(rows, "train")
    new = start.run([start.record(r) for r in training], [0.2, 0.0])
    old = base.run([base.record(r) for r in training], [fitted["parameters"]["b"]])
    for (a, _), (b, _) in zip(new, old, strict=True):
        np.testing.assert_allclose(a, b)


def test_training_only_requests_and_declines(example):
    contract, spec, rows = example
    with pytest.raises(ValueError, match="train"):
        ext.request(contract, spec, None, [rows[0] | {"trajectory_id": "val_1"}])
    assert ext.request(contract | {"balance": True}, spec, None, rows) is None
    packet = ext.request(contract, spec, None, rows)
    reply = {"kind": "none", "source": "wave"}
    trial = ext.trial(contract, spec, None, rows, packet, reply, BUDGET)
    assert set(trial) == {"choice", "original"}
    assert trial["choice"] == "original"
    with pytest.raises(ValueError, match="exact training"):
        ext.trial(contract, spec, None, rows, packet | {"drivers": {}}, reply, BUDGET)


def test_matched_budget_recovery(example):
    contract, spec, rows = example
    packet = ext.request(contract, spec, None, rows)
    reply = {"kind": "sin", "source": "wave"}
    trial = ext.trial(contract, spec, None, rows, packet, reply, BUDGET)
    assert trial["choice"] == "extended"
    assert trial["extended"]["fit"]["budget"] == trial["refit"]["fit"]["budget"]
    assert trial["extended"]["fit"]["parameters"]["zzShapeGain"] == pytest.approx(
        0.065, abs=0.002
    )
    assert trial["extended"]["audit"]["nmse"] < trial["refit"]["audit"]["nmse"] / 100


def test_admission_precedes_ranking_and_requires_margin():
    arms = {
        k: {"audit": {"nmse": v, "reasons": []}}
        for k, v in zip(
            ("original", "refit", "extended"), (0.09, 0.05, 0.048), strict=True
        )
    }
    assert ext._choice(arms) == "refit"
    arms["extended"]["audit"] = {"nmse": 0.0, "reasons": ["event or target regression"]}
    assert ext._choice(arms) == "refit"
    arms["refit"]["audit"]["nmse"] = 0.09 - 1e-13
    assert ext._choice(arms) == "original"
