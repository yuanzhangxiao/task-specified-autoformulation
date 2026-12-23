"""Synthetic custody, reference and tamper checks. No test labels are read."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.official_test import custody, design, reference
from tests.test_formal_evaluation import _study


def test_protocol_schedule_locks():
    spec = design.design()
    groups = design.protocols(spec)
    assert len(groups) == 6
    for rows in groups.values():
        assert len(rows) == 6 and all(r.split == "test" for r in rows)
    spec["reserved"]["T2"] = "a" * 64
    with pytest.raises(ValueError, match="Changed reference schedules"):
        design.protocols(spec)


def test_pulses_are_input_only_and_controlled():
    settings = design.design()["detention"]
    rows = design.storms(settings)
    up, down, both, neither, wet, pulses = rows
    assert all("targets" not in row for row in rows)
    assert all(len(row["time"]) == 61 for row in rows)
    assert np.max(up["inflow_up"]) == 120 and np.max(up["inflow_down"]) == 0
    assert np.array_equal(down["inflow_down"], both["inflow_down"])
    assert np.array_equal(up["inflow_up"], both["inflow_up"])
    assert np.array_equal(wet["inflow_down"], pulses["inflow_down"])
    assert not np.any(neither["inflow_up"] + neither["inflow_down"])
    assert np.sum(pulses["inflow_up"]) * 4 == pytest.approx(24 * 80 + 36 * 85)
    settings["blocks"][0]["runs"][0] = "unknown"
    with pytest.raises(ValueError):
        design.storms(settings)


def test_noise_uses_pinned_split_index_and_respects_gauges():
    opt = {"root_seed": 345, "split_index": 2, "noise_fractions": [0, 0.01]}
    clean = [[0.2, 0.3, 0.4], [0.2, 0.4, 0.5]]
    inputs = [
        {
            "initial_up": 0.7,
            "initial_down": 0.2,
            "time": np.arange(3),
            "inflow_up": np.zeros(3),
            "inflow_down": np.zeros(3),
        }
    ] * 2
    a = reference.observations(opt, "independent", 1, inputs, clean, 2)
    assert a == reference.observations(opt, "independent", 1, inputs, clean, 2)
    expected = np.random.default_rng(np.random.SeedSequence([345, 1, 1, 2]))
    noise = expected.normal(0, 0.02, (2, 3))
    noise[:, 0] = 0
    assert [r["targets"]["h_down"] for r in a] == (clean + noise).tolist()
    assert [r["covariates"]["initial_up"] for r in a] == [0.7, 0.7]
    b = reference.observations(opt, "coupled", 0, inputs, clean, 3)
    assert [r["targets"]["h_down"] for r in b] == clean
    clean[0][0] += 1
    with pytest.raises(ValueError, match="start"):
        reference.observations(opt, "independent", 0, inputs, clean, 2)


def test_solver_disagreement_is_not_a_new_draw(monkeypatch):
    def solve(data, case, method=None):
        return {
            "states": [[0.0], [1.0 if method else 0.0]],
            "maximum_relative_balance_error": 0,
        }

    monkeypatch.setattr(reference.detention, "reference_rollout", solve)
    with pytest.raises(ValueError, match="reference audit"):
        reference._basin_event({}, "coupled")


def _trial(monkeypatch):
    method, rows = _study()
    for i, r in enumerate(rows):
        r["trajectory_id"] = design.neutral(i)
    unit = {
        "variants": 1,
        "panels": 1,
        "method": method[ids.DIGEST],
        "events": len(rows),
        "events_per_variant": len(rows),
        "histories": len(rows),
        "scored_samples": sum(len(r["time"]) - 1 for r in rows),
    }
    plan = {"clean_training_sd": {}}
    monkeypatch.setattr(custody, "preflight", lambda *_: (unit, method, plan))
    monkeypatch.setattr(reference, "reserved", lambda *_: ({"example": rows}, {}))
    monkeypatch.setattr(reference, "basins", lambda *_: ({}, {}))
    return unit, method, rows, content_hash(plan)


def test_one_time_custody_and_no_answer_leak(tmp_path, monkeypatch):
    _, _, rows, key = _trial(monkeypatch)

    def run(name):
        return custody.publish(
            tmp_path / "model",
            tmp_path / "source",
            tmp_path / "public",
            tmp_path / name,
            key,
            1,
        )

    a = run("a")
    rows[0]["targets"]["y"][-1] += 100
    b = run("b")
    assert a["request"] == b["request"] and a["outcomes"] != b["outcomes"]
    raw = (tmp_path / "a/public/requests.json").read_text()
    assert json.loads(raw)["split"] == "test"
    assert "test_000" not in raw and "targets" not in raw
    monkeypatch.setattr(reference, "reserved", lambda *_: pytest.fail("regenerated"))
    assert run("a") == a
    (tmp_path / "a/private/source/example.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed publication"):
        run("a")


def test_wrong_plan_stops_before_simulation(tmp_path, monkeypatch):
    _trial(monkeypatch)
    monkeypatch.setattr(
        reference, "reserved", lambda *_: pytest.fail("read hidden data")
    )
    with pytest.raises(ValueError, match="Unregistered"):
        custody.publish(
            tmp_path / "model",
            tmp_path / "source",
            tmp_path / "public",
            tmp_path / "out",
            "0" * 64,
            2,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("error", ["panel", "count", "order", "role", "roster"])
def test_roster_rejects_changed_pairs_and_counts(monkeypatch, error):
    spec, method, rows, _ = _trial(monkeypatch)
    method["tasks"]["alias"] = method["tasks"]["example"]
    panels = {"example": rows, "alias": deepcopy(rows)}
    for k in ["variants", "events", "histories", "scored_samples"]:
        spec[k] *= 2
    assert custody._validate(panels, spec, method)["observed_panels"] == 1
    if error == "panel":
        panels["alias"][0]["targets"]["y"][-1] += 1
    if error == "count":
        spec["scored_samples"] += 1
    if error == "order":
        panels["alias"][0]["trajectory_id"] = "x"
    if error == "role":
        panels["alias"][0]["targets"] = {}
    if error == "roster":
        panels.pop("example")
    with pytest.raises(ValueError):
        custody._validate(panels, spec, method)
