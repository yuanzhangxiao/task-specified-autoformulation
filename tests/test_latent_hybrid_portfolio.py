"""Protect an independently fitted incumbent and diagnose inactive inputs."""

from copy import deepcopy
from dataclasses import make_dataclass

import numpy as np
import pytest

from scripts.latent_hybrid import ablation, portfolio, report
from scripts.shape_screen.flow import Schedule


def metrics(loss: float) -> dict:
    return {
        "problems": [],
        "check_nmse": loss,
        "report": {
            "nmse": loss,
            "per_target": {"y": loss},
            "events": {"e0": {"y": loss}},
            "reasons": [],
            "landmarks": [],
            "repeated": [],
            "contrasts": {"scope": {}, "pairs": []},
            "shapes": [{"row": 0, "output": 0, "tests": {"phase": {"ok": True}}}],
        },
    }


def test_shape_failure_excludes_better_aggregate_and_unstable_improvement():
    ref, other = metrics(1.0), metrics(0.7)
    assert portfolio.decision(ref, other)["protected"]
    other["report"]["shapes"][0]["tests"]["phase"]["ok"] = False
    result = portfolio.decision(ref, other)
    assert result["lower"] and not result["protected"]
    assert result["issues"] == ["feature/0/0/phase"]
    other = metrics(0.7)
    other["check_nmse"] = 1.1
    assert portfolio.decision(ref, other)["issues"] == ["no_stable_improvement"]
    other["problems"] = ["graph_or_contract"]
    assert not portfolio.decision(ref, other)["lower"]
    assert not portfolio.decision(ref, {"problems": ["no_model"]})["protected"]
    with pytest.raises(ArithmeticError):
        portfolio.decision(ref, metrics(float("nan")))
    with pytest.raises(ArithmeticError):
        portfolio.decision({"problems": ["missing"]}, ref)


def test_activity_uses_actual_inputs_and_full_precision_simulated_outputs():
    case = {
        "names": {"d": "q", "t": "y"},
        "decisions": {"algorithm": {"id": "a"}, "provider_hybrid": {"id": "b"}},
        "fits": {
            "a": {"offer": {"link": ["d", "t", 1], "center": 2}},
            "b": {"offer": {"link": ["t", "t", 1], "center": 1}},
        },
    }
    events = [
        {"schedule": {"time": [0, 1], "inputs": {"q": [2, 2]}, "auxiliaries": {}}}
    ]
    forecasts = {"c": [{"y": [1, 1]}], "p": [{"y": [1, 1 + 1e-12]}]}
    labels = {"frozen": "c", "algorithm": "c", "provider_hybrid": "p"}
    data = report.excitation(case, events, forecasts, labels)
    assert data["algorithm"]["active"] == [False]
    assert data["provider_hybrid"] == {
        "active": [True],
        "from_frozen": [0],
        "from_control": [0],
    }
    missing = deepcopy(case)
    missing["decisions"]["algorithm"]["id"] = None
    assert (
        report.excitation(missing, events, forecasts, labels)["algorithm"]["active"]
        is None
    )
    with pytest.raises(ValueError, match="count"):
        report.excitation(case, [], forecasts, labels)
    events[0]["schedule"]["inputs"]["y"] = [0, 0]
    with pytest.raises(ValueError, match="Ambiguous"):
        report.excitation(case, events, forecasts, labels)
    del events[0]["schedule"]["inputs"]["y"]
    events[0]["schedule"]["time"].append(2)
    with pytest.raises(ValueError, match="clock"):
        report.excitation(case, events, forecasts, labels)


def test_counterfactual_uses_only_driver_start_and_keeps_original_intact():
    cls = make_dataclass("SmallLaw", ["levels", "targets", "schedules"])
    s = Schedule(np.array([2.0, 0.0]), np.zeros((3, 1)), np.ones(2))
    law = cls(["d", "z"], ["d"], [s, s])
    info = {"driver": "d", "hidden": "z", "origin": 2.0, "scale": 5.0}
    events = [{"initial": {"d": 12.0}}, {"initial": {"d": -8.0}}]
    changed = ablation.aligned(law, info, events)
    assert [c.start.tolist() for c in changed.schedules] == [[2.0, 2.0], [2.0, -2.0]]
    assert s.start.tolist() == [2.0, 0.0]
    with pytest.raises(ValueError, match="independent"):
        ablation.aligned(law, info | {"driver": "z"}, events)
    events[1]["initial"]["d"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        ablation.aligned(law, info, events)
