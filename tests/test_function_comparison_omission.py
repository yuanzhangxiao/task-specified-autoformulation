"""Post-hoc representability checks on artificial signals and arbitrary roles."""

from dataclasses import asdict, replace
from fractions import Fraction

import numpy as np
import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.feedback_paths.public import Brief
from scripts.function_comparison.omission import inspect
from scripts.independent_verifier.training import Training
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator
from tests.test_rivals_grammar import problem


def event(i, h, *, start=0.0, drive=1.0, extra=0.0):
    return {
        "trajectory_id": f"train_{i:03}",
        "time": [0.0, 1.0, 2.0],
        "inputs": {"drive": [0.0, drive, drive]},
        "auxiliaries": {"load": [0.0, h, 0.0]},
        "covariates": {},
        "targets": {"position": [start, 1.0 + h, 2.0 + extra]},
    }


def test_missing_driver_bound_not_sum_of_pairs():
    rows = [event(i, x) for i, x in enumerate([-1, 0, 1])]
    rows += [event(3, 2, start=1.0), event(4, -1, drive=2.0)]
    t = Training.prepare(brief(), rows)
    _, model = oscillator()
    r = inspect(t, asdict(model))
    assert r["status"] == "positive"
    # Group SSE is 2 on the first sample only. Three events plus two singletons.
    sd = Fraction(t.data.info["sd"]["position"])
    expected = 1 / (5 * sd**2)
    assert 0 < r["nmse_floor"] <= expected
    assert r["nmse_floor"] == pytest.approx(float(expected))
    assert r["targets"]["y1"]["unreachable"]["u2"]["positive_groups"] == [[0, 1, 2]]
    reordered = Training.prepare(brief(), rows[::-1])
    assert inspect(reordered, asdict(model))["nmse_floor"] == pytest.approx(
        float(expected)
    )
    extra = Flow(("+z1",), "level", ("u2",))
    repaired = replace(model, flows=(*model.flows, extra))
    assert inspect(t, asdict(repaired))["targets"]["y1"]["unreachable"] == {}
    assert inspect(t, asdict(repaired))["status"] == "no_positive_bound"


def test_unusable_evidence_and_illegal_new_edges():
    rows = [event(0, 2), event(1, 2, extra=1)]
    t = Training.prepare(brief(), rows)
    model = asdict(oscillator()[1])
    assert inspect(t, model)["status"] == "inconsistent_clean_repeats"
    assert (
        inspect(replace(t, noisy=True), model)["status"] == "unsupported_observations"
    )
    sparse = replace(t, measured=np.array([True, False, True, True]))
    assert inspect(sparse, model)["status"] == "unsupported_observations"
    task = t.brief.task.model_copy(
        update={"initialization": "shared_causal_initialization"}
    )
    x = replace(t, brief=replace(t.brief, task=task))
    assert inspect(x, model)["status"] == "unsupported_initialization"
    axes = [{"name": "u2", "center": 0, "scale": 1}] * 2
    with pytest.raises(ValueError, match="cannot add"):
        inspect(t, model, {"target": "y1", "axes": axes, "scale": 1, "term": {}})


def test_multi_target_joint_omission_and_nonidentified_individuals():
    task = problem(
        ["pulse"],
        ["angle", "torque"],
        [{"source": "pulse", "target": "angle", "kind": "path"}],
        ["speed", "force"],
    )
    rows = []
    for i in (0, 1):
        rows.append(
            {
                "trajectory_id": f"train_{i:03}",
                "time": [0.0, 1.0, 2.0],
                "inputs": {"pulse": [1, 0, 0]},
                "auxiliaries": {"speed": [0, i, 0], "force": [0, 2 * i, 0]},
                "targets": {"angle": [0, 2 * i, 1], "torque": [0, i, 2]},
                "covariates": {},
            }
        )
    t = Training.prepare(Brief("", task), rows)
    model = Model(
        ("zero",),
        tuple(
            Flow(("+" + b,), "level", (a,))
            for a, b in [("u1", "z1"), ("z1", "y1"), ("y1", "y2"), ("u2", "y2")]
        ),
    )
    result = inspect(t, asdict(model))
    first, second = result["targets"].values()
    assert first["joint"]["nmse_floor"] > 0
    assert result["nmse_floor"] == pytest.approx(first["joint"]["nmse_floor"] / 2)
    assert set(second["unreachable"]) == {"u3"}
    for item in (*first["unreachable"].values(), second["joint"]):
        assert item["matched_groups"] == item["nmse_floor"] == 0


def test_readout_and_abstentions_never_certified(monkeypatch, tmp_path):
    from scripts.function_comparison import omission

    t = Training.prepare(brief(), [event(0, 0), event(1, 2)])
    base = {"primary": None}
    monkeypatch.setattr(omission.forecast, "model", lambda *_: (t, base))
    assert (
        omission.discovery(tmp_path, tmp_path, "pin")["status"] == "unsupported_parent"
    )
    option = {"readout": {}}
    selected = {"fit": {"option": option}}
    base.update(
        primary="m", strategies={"m": {"forecast": "n", "selected": {"n": selected}}}
    )
    report = omission.discovery(tmp_path, tmp_path, "pin")
    assert report["status"] == "unsupported_parent"
    selected["fit"]["option"] = {"model": asdict(oscillator()[1])}
    report = omission.discovery(tmp_path, tmp_path, "pin")
    assert report["status"] == "positive" and report["model"] == "pin"
