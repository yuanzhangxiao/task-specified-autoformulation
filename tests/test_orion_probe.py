"""Inputs and submission checks only. Never simulate an unanswered request."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.orion_probe import fixture, score


def test_public_inputs_are_separate_and_deterministic(tmp_path, monkeypatch):
    original = fixture.integrate
    calls = []

    def training_only(spec):
        assert spec in fixture.TRAIN and spec not in fixture.REQUESTS
        calls.append(spec)
        return original(spec)

    monkeypatch.setattr(fixture, "integrate", training_only)
    manifest = fixture.prepare(tmp_path)
    assert fixture.prepare(tmp_path) == manifest
    assert tuple(calls) == fixture.TRAIN
    _, train, requests = fixture.check(tmp_path)
    assert len(train) == 8 and len(requests) == 4
    assert [r["trajectory_id"] for r in train] == [f"train_{i:03d}" for i in range(8)]
    assert all(np.ptp(r["inputs"]["control"]) > 0 for r in train)
    assert all(
        len(r["time"]) == 201 and set(r) == set(inputs(train[0])) for r in requests
    )
    assert len({tuple(r["inputs"]["control"]) for r in [*train, *requests]}) == 12
    assert all(
        inputs(row) == fixture.request(spec)
        for row, spec in zip(train, fixture.TRAIN, strict=True)
    )
    assert all(np.isfinite(r["targets"]["reading"]).all() for r in train)
    p = tmp_path / "requests.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(ValueError, match="changed"):
        fixture.prepare(tmp_path)


def test_disjoint_integrators_on_training_only():
    example = fixture.TRAIN[0]
    ref = score._reference(example)
    assert ref["max_solver_difference"] < 1e-8
    assert ref["reference"][0] == example[0]


def test_coverage_and_error_ignore_start():
    q = {"time": [1, 2, 3], "initial": {"y": 1.0}}
    fake = {
        "design": content_hash(q),
        "methods": {"selected": "method"},
        "attempts": {"method": {"status": "forecast", "predicted": {"y": [5, 4, 5]}}},
        "parent_fallback": False,
    }
    p = score._item(q, fake)
    failed = {"status": "failure"}
    records = {"default": {"records": [p, failed]}, "intervals": {"records": [p, p]}}
    out = score.summarize(records, [{"reference": [1, 2, 3]}] * 2, 4.0)
    assert out["default"]["covered"] == 1 and out["default"]["mean"] is None
    assert out["intervals"]["max_start_gap"] == 4
    assert out["intervals"]["mean"] == 1
    assert out["intervals_minus_default"] == [0, None]
    with pytest.raises(ValueError, match="order"):
        score._item({}, fake)
    fake["attempts"]["method"]["predicted"]["y"][1] = np.inf
    with pytest.raises(ValueError, match="Malformed"):
        score._item(q, fake)


def test_bad_submissions_block_generation(tmp_path, monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("No reference generation during submission checks")

    monkeypatch.setattr(fixture, "integrate", forbid)
    q = [{"initial": {"z": 2}, "time": [0, 1]}]
    monkeypatch.setattr(
        fixture, "check", lambda root: ({"artifact_sha256": "packet"}, [], q)
    )
    files = {}
    for arm, method in score.ARMS.items():
        item = {
            "design": content_hash(q[0]),
            "methods": {"selected": "issued"},
            "attempts": {"issued": {"status": "forecast", "predicted": {"z": [2, 1]}}},
            "parent_fallback": False,
        }
        record = {
            "requests": content_hash(q),
            "forecasts": [item],
            "code": content_hash(method.identity()),
            "choice": "prior",
        }
        if arm == "intervals":
            record.update(interval_review={"reason": "test"}, earlier_choice="other")
        path = tmp_path / (arm + ".json")
        saved = sealed_write(path, record)
        files[arm] = (path, saved["artifact_sha256"])
    with pytest.raises(ValueError, match="Both"):
        score.score(tmp_path, {})
    bad = deepcopy(files)
    bad["default"] = (files["default"][0], "incorrect")
    with pytest.raises(ValueError, match="digest"):
        score.score(tmp_path, bad)
    with pytest.raises(ValueError, match="original decision"):
        score.score(tmp_path, files)
    assert not (tmp_path / "evaluation").exists()
