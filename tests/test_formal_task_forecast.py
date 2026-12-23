"""Forecasting by public name verifies the mapping and preserves scientific roles."""

from copy import deepcopy

import pytest

from autoformalism.research.formal_task import Task
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_tasks import forecast, positions
from tests.test_formal_task import case
from tests.test_graph_release_contrasts import _events


def test_named_requests_map_by_role_and_reject_target_history():
    task = Task.model_validate(case())
    samples = [inputs(q) for q in _events()]
    original = deepcopy(samples)
    _, values, _ = positions.number(task, _events())
    assert forecast.requests(task, samples) == [inputs(q) for q in values]
    assert samples == original
    for bad in [
        [],
        [samples[0] | {"targets": _events()[0]["targets"]}],
        [samples[0] | {"initial": {"u": 1}}],
        [samples[0] | {"inputs": {"absent": [1, 2]}}],
        [samples[0] | {"time": [0, 0]}],
    ]:
        with pytest.raises(ValueError):
            forecast.requests(task, bad)


def test_relabeling_needs_a_bound_task_and_a_verified_request(monkeypatch):
    task = Task.model_validate(case())
    samples = [inputs(q) for q in _events()]
    info = forecast.binding(task, "p", "m")
    key = info["artifact_sha256"]
    assert forecast.validate(info, key) == task
    with pytest.raises(ValueError, match="mapping"):
        forecast.validate(info, "other")
    tamper = deepcopy(info)
    tamper["names"] = dict.fromkeys(info["names"], "other")
    with pytest.raises(ValueError, match="mapping"):
        forecast.validate(tamper, key)

    monkeypatch.setattr(forecast.predict, "load", lambda *args: (0, {"public": "p"}))

    def once(_, item, event):
        return {
            "design": content_hash(event),
            "predicted": {
                k: [value] * len(event["time"]) for k, value in event["initial"].items()
            },
            "fallback": False,
        }

    monkeypatch.setattr(forecast.predict, "one", once)
    out = forecast.forecast(None, info, key, samples)
    assert out["selection"] == "m"
    assert out["predictions"][0]["predicted"]["y"][0] == samples[0]["initial"]["y"]
    assert out["predictions"][0]["design"] == content_hash(samples[0])
    with pytest.raises(ValueError, match="does not belong"):
        wrong = forecast.binding(task, "q", "m")
        forecast.forecast(None, wrong, wrong["artifact_sha256"], samples)
    monkeypatch.setattr(
        forecast.predict, "one", lambda *args: once(*args) | {"predicted": {}}
    )
    with pytest.raises(ValueError, match="incomplete"):
        forecast.forecast(None, info, key, samples)
