"""A fitted oscillator may see supplied histories and measured starts only."""

import json
from copy import deepcopy

import pytest

from scripts.feedback_paths import integrate
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import training
from scripts.model_discovery import forecast, pipeline
from tests.test_model_discovery_inputs import fresh
from tests.test_model_discovery_pipeline import one


def test_blinded_forecasts(tmp_path, monkeypatch):
    one(monkeypatch)
    p, s, d = fresh(tmp_path)
    fit = pipeline.run(p, s, d)
    t = training.receive(p)
    batch = [
        {"slot": str(i), "schedule": integrate.inputs(row)}
        for i, row in enumerate(t.rows[:2])
    ]
    obj = {"packet": p.name, "batch": batch}
    q = tmp_path / "q.json"
    q.write_text(json.dumps(obj))
    dest = tmp_path / "predictions"
    args = (p, d, fit[ids.DIGEST], q, dest)
    pin = forecast.run(*args)
    answer = ids.read(dest / "forecasts.json", pin)
    assert forecast.run(*args, verify=True) == pin
    for i, v in answer["responses"].items():
        curve = v["forecast"]["curve"]
        assert not curve["fallback"]
        assert (
            curve["targets"]["position"][0] == t.rows[int(i)]["targets"]["position"][0]
        )
    with pytest.raises(ValueError, match="commitment"):
        forecast.model(p, d, "f" * 64)
    for alteration in [{"targets": {}}, {"time": [False, True]}, {"time": [2, 0]}]:
        bad = deepcopy(obj)
        bad["batch"][0]["schedule"].update(alteration)
        with pytest.raises(ValueError):
            forecast.issue_batch(t.brief, fit, bad)
    with pytest.raises(ValueError):
        forecast.validate(t.brief, p.name, obj | {"batch": [batch[0]] * 2})
    for missing in (True, False):
        if missing:
            row = fit | {"primary": None, "strategies": {}}
        else:
            row = fit
            monkeypatch.setattr(
                forecast.issue,
                "simulate",
                lambda *args: (None, {"issues": ["diverged"]}),
            )
        delivered = forecast.issue_batch(t.brief, row, obj)["0"]["forecast"]
        assert delivered["served"] == "persistence"
        assert delivered["curve"]["fallback"] and not delivered["supported"]
        assert delivered["issues"]
