"""Separate eligibility, experiment design and observation in small controls."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.model_discovery import comparisons, probe_readings, probes

SIGNATURE = {
    "kind": "route_via",
    "role": "required",
    "actor": "internal",
    "source": "u1",
    "target": "y1",
}


def fixture(theta):
    find = {
        "claim": {**SIGNATURE, "citation": "r", "status": "consistent"},
        "participants": ["z1"],
    }
    item = {
        "mathematical_grade": "supported",
        "findings": [find],
        "fit": {"option": {"model": {}}, "result": {"theta": [theta]}},
    }
    return {
        "mapping": {"revision": {"forecast": "k"}},
        "models": {"k": item},
        "reading": {"r": 0},
        "limits": [],
    }


def measure(y):
    ref = {"links": [{"citation": "r", "claim": SIGNATURE}]}
    result = {"status": "ready", "sensors": {"q": {"assignment": {"eligible": ["z1"]}}}}
    return {
        "models": {"k": {"primary": result, "refined": result}},
        "references": {"q": ref},
        "observations": {"q": y},
        "panel": "panel",
        "events": ["a", "b"],
        "lengths": [3, 3],
    }


def setup(monkeypatch):
    task = SimpleNamespace(
        brief=None, rows=[{"trajectory_id": i, "time": [0, 2, 4]} for i in ["a", "b"]]
    )
    monkeypatch.setattr(
        comparisons, "design", lambda *_: [comparisons.Pair(0, 1, "u1")]
    )

    def exact(t, fit, parts):
        a = fit["result"]["theta"][0]
        return {"z1": np.array([0.0, 1.0, a, 0.0, 0.0, 0.0])}

    monkeypatch.setattr(probes.channels, "trace", exact)
    return task, {"left": fixture(1), "right": fixture(-1)}


def test_measurement_follows_lock(monkeypatch):
    task, reports = setup(monkeypatch)
    study = probes.plan(task, reports) | {"interpretations": list(reports)}
    pair = study["roles"][0]["comparisons"][0]
    assert pair["comparisons"]["same"]["time"] == 2
    assert pair["comparisons"]["opposite"]["sample"] == 2
    audits = {k: measure([0.0, 4.0, 3.0, 0.0, 0.0, 0.0]) for k in reports}
    (decision,) = probe_readings.judge(study, audits)
    assert decision["status"] == "conditional_sign_test"
    match = decision["compatible_signs"]
    assert study["models"][pair["models"][match]][0]["interpretation"] == "left"
    with pytest.raises(ValueError, match="Missing"):
        probe_readings.judge(study, {})
    audits["right"]["observations"]["q"][2] = -2.0
    with pytest.raises(ValueError, match="Different"):
        probe_readings.judge(study, audits)
    for r in audits.values():
        r["observations"]["q"][2] = -2.0
        r["references"]["q"]["links"].clear()
    assert probe_readings.judge(study, audits)[0]["status"] == "no_unique_sensor_link"
    assert probes.plan(task, reports)["roles"] == study["roles"]


def test_no_combining_multiple_or_ineligible_actors(monkeypatch):
    task, reports = setup(monkeypatch)
    reports["same"] = deepcopy(reports["left"])
    assert len(probes.inventory(reports)) == 2
    reports["right"]["models"]["k"]["findings"][0]["participants"].append("z2")
    outcome = probes.plan(task, reports)["roles"][0]
    assert not outcome["comparisons"]
    assert list(outcome["excluded"].values()) == ["ambiguous_actor"]
    reports["right"]["models"]["k"]["mathematical_grade"] = "unresolved"
    assert len(probes.inventory(reports)) == 1
    reports["right"]["reading"] = {}
    with pytest.raises(ValueError, match="same interpretation"):
        probes.plan(task, reports)
