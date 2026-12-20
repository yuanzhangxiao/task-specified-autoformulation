"""Signed export checks using renamed controls and independent RHS probes."""

import json

import numpy as np
import pytest

from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import pipeline
from scripts.orion_cycles import oscillator as lagged
from scripts.orion_feedback.dynamics import rhs
from scripts.orion_stability import oscillator as opposing
from scripts.orion_unified.oscillators import cycle, describe, feedback, oscillator


def record(engine, changes, family="modulated"):
    """Keep the output name equal to the local memory symbol deliberately."""
    props = {
        "scales": {
            "time": 3,
            "input": 1.5,
            "output": 2,
            "input_origin": -1,
            "output_origin": -3,
        },
        "input": "excitation",
        "target": "m",
    }
    values = {
        k: float(min(max(0.0, lo), hi))
        for k, lo, hi in zip(engine.NAMES, engine.LOW, engine.HIGH, strict=True)
    }
    values.update(activation0=0.2, **changes)
    if engine != feedback:
        return feedback._seal(
            {
                **props,
                "parameters": values,
                "orientation": [-1, 1],
                "protocol": engine.VERSION,
                "equations": engine.equations(),
            }
        )
    names = feedback.NAMES[: feedback.FAMILIES[family]]
    child = feedback._seal(
        {
            **props,
            "family": family,
            "parameters": {n: values[n] for n in names},
            "equations": feedback._equations(family == "additive"),
            "protocol": feedback.PROTOCOL,
        }
    )
    search = feedback._seal(
        {
            "protocol": feedback.PROTOCOL,
            "training_only": True,
            "models": {family: child},
            "chosen": family,
        }
    )
    return feedback._seal(
        {
            "status": "graph",
            "training_only": True,
            "scientific_status": "unresolved",
            "method": content_hash(pipeline.identity()),
            "search": search,
            "models": {"selected": family},
            "projection": {
                "contract": {
                    "family": "feedback",
                    "target": "m",
                    "drivers": ["excitation"],
                }
            },
        }
    )


@pytest.mark.parametrize(
    ("engine", "method", "field"),
    [
        (feedback, "feedback", rhs),
        (cycle, "cycle", lagged.field),
        (oscillator, "oscillator", opposing.field),
    ],
)
def test_direct_dependencies_follow_numerical_field(engine, method, field):
    """Perturb each node separately with no simulated history or graph traversal."""
    params = {k: 0.25 for k in engine.NAMES if k != "activation0"}
    params["amplitude"] = 1.0
    for changes in ({}, params):
        model = record(engine, changes)
        out = describe(method, model)
        assert out == json.loads(json.dumps(out, allow_nan=False))
        assert out["graph_scope"] == "structural"
        assert out["initials"]["m"] == "measured_start"
        assert out["initials"]["@m"] == 0.0
        assert out["equations"]["orientation"] == (
            [1, 1] if engine == feedback else [-1, 1]
        )
        states = list(out["equations"]["states"].values())
        assert set(states) == set(out["initials"])
        assert out["initials"][states[1]] == 0.2
        p = [out["parameters"][k] for k in engine.NAMES]
        probe = np.array([-0.37, 0.1, 0.24, -0.05, 0.35])
        y = np.array(field(probe[:4], probe[4], p))
        for name, change in zip([*states, "excitation"], np.eye(5) * 0.11, strict=True):
            z = probe + change
            delta = np.array(field(z[:4], z[4], p)) - y
            active = [name in out["dependencies"][k] for k in states]
            assert active == (np.abs(delta) > 1.0e-10).tolist()


def test_exact_memory_cancellation_and_modulation():
    cancelled = record(feedback, {"drive": 1.0, "innovation": 1.0})
    out = describe("feedback", cancelled)
    assert out["dependencies"]["@a"] == ["@a", "@r", "excitation"]
    out["equations"]["initial"]["m"] = "changed"
    assert describe("feedback", cancelled)["equations"]["initial"]["m"] == "0"
    modulated = record(feedback, {"drive": 1.0, "innovation": 1.0, "modulation": 0.125})
    assert "@m" in describe("feedback", modulated)["dependencies"]["@a"]
    additive = record(feedback, {"drive": 1.0}, family="additive")
    assert describe("feedback", additive)["dependencies"]["@a"] == ["@a", "@m", "@r"]


@pytest.mark.parametrize(
    ("engine", "method", "changes", "affected"),
    [
        (cycle, "cycle", {"speed_gain": 0.1}, ["@v", "@x"]),
        (cycle, "cycle", {"tilt_gain": 0.1}, ["@x"]),
        (oscillator, "oscillator", {"self_modulation": 0.1}, ["@v", "@x"]),
        (oscillator, "oscillator", {"frequency_gain": 0.1}, ["@v"]),
    ],
)
def test_memory_interaction_does_not_imply_direct_input(
    engine, method, changes, affected
):
    out = describe(method, record(engine, changes))["dependencies"]
    assert sorted(k for k, v in out.items() if "@m" in v and k != "@m") == affected
    assert all("excitation" not in v for k, v in out.items() if k != "@m")


def test_invalid_edges_or_roles_rejected():
    model = record(cycle, {})
    model.pop("artifact_sha256")
    for update in (
        {"input": "@v"},
        {"orientation": [True, -1]},
        {"scales": model["scales"] | {"time": 0}},
        {"equations": {}},
        {"parameters": model["parameters"] | {"amplitude": False}},
    ):
        with pytest.raises(ValueError):
            describe("cycle", feedback._seal(model | update))
    auto = record(feedback, {})
    auto.pop("artifact_sha256")
    auto["projection"]["contract"]["target"] = "unrelated"
    with pytest.raises(ValueError, match="roles"):
        describe("feedback", feedback._seal(auto))
