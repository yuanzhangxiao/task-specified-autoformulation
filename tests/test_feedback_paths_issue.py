"""Forecast with simulated dependencies or identify the precise fallback."""

from dataclasses import asdict

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.feedback_paths import fit, graph, integrate, issue
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator
from tests.test_rivals_grammar import problem
from tests.test_rivals_routes import data


def example():
    r, model = oscillator()
    b = brief()
    d = integrate.Data.prepare(b, r)
    request = inputs(r[0])
    trial = {
        "option": {"origin": "algorithm", "label": "return", "model": asdict(model)},
        "result": fit.train(b, d, model, 0),
        ids.DIGEST: "trial",
    }
    info = {"selected": {k: {"key": "r1"} for k in ("F", "D", "H")}, "settings": d.info}
    backup = {
        "method": "control",
        "model": "inert",
        "fallback": False,
        "scientific_eligible": False,
        "design": ids.content_hash(request),
        "predicted": {"position": [0.0] * len(request["time"])},
    }
    return b, info, trial, request, backup


def test_target_input_and_supplied_intermediate_can_all_drive_a_hidden_state():
    """The simulation consumes initial targets and the allowed supplied streams."""
    b = Brief(
        "Two meters and a known load drive a shared feedback loop.",
        problem(
            ["command"],
            ["meter", "second"],
            [{"source": "command", "target": "meter", "kind": "delayed_path"}],
            ["known_load"],
        ),
    )
    model = graph.Model(
        ("zero",),
        (
            graph.Flow(("+z1",), "level", ("u1",)),
            graph.Flow(("+z1",), "level", ("u2",)),
            graph.Flow(("-z1",), "level", ("y1",)),
            graph.Flow(("-z1",), "level", ("z1",)),
            graph.Flow(("+y1",), "level", ("z1",)),
            graph.Flow(("+y1",), "level", ("y2",)),
            graph.Flow(("-y2",), "level", ("y1",)),
        ),
    )
    record = {
        "option": {"model": asdict(model)},
        "result": {"theta": [0.02] * 7, "issues": []},
    }
    train, *_, omitted = data(b.task)
    info = integrate.Data.prepare(b, [train]).info

    def predict():
        values, checks = issue.simulate(b, info, record, inputs(omitted))
        assert not checks["issues"]
        return values["meter"]

    expected = predict()
    for v in omitted["targets"].values():
        v[1:] = [1000.0] * (len(v) - 1)
    assert predict() == expected
    for role, key in (
        ("targets", "second"),
        ("inputs", "command"),
        ("auxiliaries", "known_load"),
    ):
        v = omitted[role][key]
        v[0] += 1.0
        assert not np.allclose(predict(), expected)
        v[0] -= 1.0


def test_full_path_replay_and_immutable_schedules():
    b, info, trial, q, orig = example()
    got = issue.forecasts(b, info, {"r1": trial}, [q], [orig], [orig])
    assert got[0]["arms"]["H"]["method"] == "return"
    assert got[0]["arms"]["original"]["predicted"] == orig["predicted"]
    cur = got[0]["arms"]["F"]["predicted"]["position"]
    assert cur[0] == 0 and np.std(cur) > 0.01
    with pytest.raises(ValueError, match="exactly"):
        issue.simulate(b, info["settings"], trial, q | {"targets": {}})
    with pytest.raises(ValueError, match="order"):
        issue.forecasts(
            b, info, {"r1": trial}, [q], [orig | {"design": "other"}], [orig]
        )
    broken = trial["option"]["model"] | {"attached": 1}
    with pytest.raises(ValueError, match="exactly"):
        graph.restore(b, broken)


def test_impossible_trial_forces_declared_fallback_only(monkeypatch):
    b, info, trial, q, orig = example()
    monkeypatch.setattr(issue, "simulate", lambda *_: (None, {"issues": ["domain"]}))
    info["selected"]["F"]["key"] = "parent"
    rec = issue.forecasts(b, info, {"r1": trial}, [q], [orig], [orig])[0]["arms"]
    assert rec["F"]["fallback"] is False
    for k in ("D", "H"):
        assert rec[k]["origin"] == "return_to_parent" and rec[k]["fallback"]
        assert not rec[k]["scientific_eligible"]
        assert rec[k]["issues"] == ["domain"]
