"""Forecast with simulated dependencies or identify the precise fallback."""

from dataclasses import asdict

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.feedback_paths import fit, graph, integrate, issue
from scripts.formal_evaluation import identity as ids
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator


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
