"""No measurement may update the discovery result or silently name a coordinate."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import (
    channels,
    cli,
    explain,
    inputs,
    monotone,
    pipeline,
    sensor_checks,
    sensors,
)
from tests.test_model_discovery_channels import additional
from tests.test_model_discovery_inputs import fresh
from tests.test_model_discovery_pipeline import one


def test_assignment_is_joint_and_hidden_only():
    def one(key):
        claim = {
            "status": "consistent",
            "citation": key,
            "role": "required",
            "kind": "route_via",
        }
        return {"claim": claim, "participants": ["z1", "z2", "y2"]}, {
            "citation": key,
            "claim": {"kind": claim["kind"]},
        }

    a, x = one("a")
    b, y = one("b")
    entry = {"findings": [a, b]}
    names = {"z1", "z2"}
    assert sensor_checks.assignment(entry, [], names)["status"] == "unlinked"
    assert sensor_checks.assignment(entry, [x], names)["status"] == "multiple"
    b["participants"] = ["z2", "y2"]
    assert sensor_checks.assignment(entry, [x, y], names)["eligible"] == ["z2"]
    a["participants"] = ["y2", "z1"]
    assert (
        sensor_checks.assignment(entry, [x, y], names)["status"]
        == "no_common_hidden_witness"
    )
    b["claim"]["status"] = "unresolved"
    with pytest.raises(ValueError, match="missing"):
        sensor_checks.assignment(entry, [y], names)


def test_forecast_sensor_separation(tmp_path, monkeypatch, capsys):
    one(monkeypatch)
    p, r, d = fresh(tmp_path)
    pin = pipeline.run(p, r, d)[ids.DIGEST]
    seal = explain.run(p, r, d, pin)
    body = ids.read(d / "interpretation.json", seal)
    extra, reading = additional(p, r)
    folder = tmp_path / "separate"
    spec = tmp_path / "reading.json"
    spec.write_text(json.dumps(reading))
    with pytest.raises(ValueError, match="separate"):
        sensors.run(p, r, d, pin, extra, reading, d / "bad")
    with pytest.raises(ValueError, match="No completed"):
        sensors.run(p, r, d, pin, extra, reading, folder, verify=True)
    cmd = ["sensors", str(p), str(r), str(d), pin, str(extra), str(spec), str(folder)]
    cli.main(cmd)
    tag = json.loads(capsys.readouterr().out)["sensors"]
    cli.main([*cmd, "--verify"])
    assert json.loads(capsys.readouterr().out)["sensors"] == tag
    q = ids.read(folder / "sensors.json", tag)
    assert q["interpretation"] == seal
    assert q["mapping"] == body["mapping"]
    outcome = q["models"][q["mapping"]["revision"]["forecast"]]
    assert outcome["identity"] == "unestablished"
    result = outcome["primary"]["sensors"]["stretch"]
    assert result["role"]["status"] == "no_coordinate"
    assert result["assignment"]["status"] == "unlinked"
    assert result["all"]["status"] == "estimated"
    assert "z1" in result["monotone"]
    assert "stretch" in outcome["sensitivity"]
    assert ids.read(d / "interpretation.json", seal) == body
    changed = deepcopy(reading)
    changed["L2"]["claims"][0]["actor"] = "internal"
    with pytest.raises(ValueError, match="differs"):
        sensors.run(p, r, d, pin, extra, changed, folder, verify=True)


def test_only_correctly_assigned_coordinate_can_explain_a_sensor(tmp_path):
    p, r, _ = fresh(tmp_path)
    t = inputs.load(p, r).data
    extra, reading = additional(p, r)
    view = channels.load(t, json.loads(r.read_text())["reading"], extra, reading)
    y = view.observations["stretch"]
    mapper = monotone.Response.build(y, view.events.lengths)
    signals = {"z1": np.zeros_like(y), "z2": 1.5 - y}
    scores = sensor_checks.inspect(
        view, "stretch", signals, {"eligible": ["z1"]}, mapper
    )
    assert scores["role"]["nmse"] >= 1
    assert scores["all"]["nmse"] < 1e-25
    assert scores["all"]["fixed"]["z2"]["all_events"]["gain"] < 0
    assert scores["positive"]["nmse"] > 1e-4
    assert scores["monotone"]["z2"]["lower"] == 0
    assert scores["monotone"]["z1"]["lower"] > 0.99
    v = replace(view, observations={"stretch": np.ones_like(y)})
    assert (
        sensor_checks.references(v)["stretch"]["constant"]["status"]
        == "constant_sensor"
    )
