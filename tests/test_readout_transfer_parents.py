"""Check gain coordinates, subset isolation and checkpoint attribution."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import readout_transfer_parents as p


def _model(count):
    keys = [
        "auto1r",
        "auto0r",
        "autoM0r",
        "auto1b0",
        "auto1b1",
        "auto1a",
        "shapeGain0",
        "shapeGain1",
        "shapeGain2",
        "shapeGain3",
        "fastRate",
        "slowRate",
        "revisionLogRate",
        *(f"revisionGain{i}" for i in range(count)),
    ]
    engine = SimpleNamespace(
        keys=keys, vector=lambda v: np.array([v[k] for k in keys], float)
    )
    return SimpleNamespace(e=engine, names=keys, active=list(range(len(keys))))


@pytest.mark.parametrize("start", p.f.STARTS)
def test_original_two_gain_coordinates_unchanged(start):
    m = _model(2)
    point = dict.fromkeys(m.names, 1.0)
    expected = p.f.controls(m, p.FAMILY, start, point)
    actual = p.controls(m, p.FAMILY, start, point)
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(a, b)


def test_filtered_gain_carries_delayed_start_only():
    model = _model(1)
    point = dict.fromkeys(model.names, 1.0)
    x, lower, upper, rate, gains = p.controls(model, p.FAMILY, "slower", point)
    assert len(gains) == 1
    assert x[gains[0]] == 25
    assert np.exp(x[rate]) / np.sqrt(300) == pytest.approx(0.1)
    assert (lower[gains[0]], upper[gains[0]]) == (0.0, 200.0)
    x, *_ = p.controls(model, p.FAMILY, "retained", point)
    assert x[gains[0]] == pytest.approx(np.sqrt(300) / np.e)
    assert all(v == 1.0 for v in point.values())
    with pytest.raises(ValueError, match="Unexpected gain"):
        p.controls(_model(3), p.FAMILY, "slower", point)
    model.active = []
    with pytest.raises(ValueError, match="all parameters free"):
        p.controls(model, p.FAMILY, "slower", point)


def test_training_subset_decodes_only_selected_rows_and_rejects_drift(tmp_path):
    target = {
        "trajectory_id": "train_001",
        "external_inputs": {},
        "fixed_covariates": {},
    }
    other = target | {"trajectory_id": "train_002"}
    encoded = json.dumps({"data": {"rows": [other, target]}}, indent=2, sort_keys=True)
    path = tmp_path / "train.json"
    # A deliberately corrupt nonmember must not be parsed as part of the panel.
    path.write_text(
        encoded.replace('"external_inputs": {}', '"external_inputs": ???', 1)
    )
    rows = [{"trajectory_id": "train_001", "inputs": {}, "covariates": {}}]
    packet = {"fit_ids": ["train_001"], "fit_data_sha256": p.f.content_hash(rows)}
    assert p._subset(packet, path) == rows
    with pytest.raises(ValueError, match="Different training subset"):
        p._subset(packet | {"fit_data_sha256": "bad"}, path)
    for payload in ([other], [target, target]):
        path.write_text(
            json.dumps({"data": {"rows": payload}}, indent=2, sort_keys=True)
        )
        with pytest.raises(ValueError, match="unique training"):
            p._subset(packet, path)


def test_parallel_adapter_is_scoped_and_resumes_both_fit_stages(tmp_path, monkeypatch):
    old = p.f.controls
    monkeypatch.setattr(p.f.dp, "edit", lambda case, family: case)
    calls = []

    def screen(case, params, family, start):
        assert p.f.controls is p.controls
        calls.append("screen")
        return {"calls": 1, "stop": "end", "parameters": {"one": 2.0}}

    def polish(case, family, params):
        assert p.f.controls is p.controls and params == {"one": 2.0}
        calls.append("polish")
        return {"calls": 1, "stop": "limit", "success": False, "parameters": params}

    monkeypatch.setattr(p.f, "trial", screen)
    monkeypatch.setattr(p.fine, "polish", polish)
    args = tmp_path, "plan", "D32", "slower", None, {}
    first = p._job(args)
    assert not first[2]["success"]
    assert first == p._job(args)
    assert calls == ["screen", "polish"] and p.f.controls is old
    with pytest.raises(ValueError, match="Upstream identity"):
        p._job((tmp_path, "changed", *args[2:]))
    assert p.f.controls is old


def test_loader_rejects_resealed_summary_without_matching_checkpoint(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(p, "inputs", lambda: {})
    monkeypatch.setattr(p, "_plan", lambda cases: {"x": 1})
    monkeypatch.setattr(p, "PARENTS", ("D32",))
    monkeypatch.setattr(p.f, "STARTS", ("slower",))
    identity = p.f.sealed_write(tmp_path / "plan.json", {"x": 1})["artifact_sha256"]
    label = "D32-slower"
    fit = {"trial": 1}
    p.f.checkpoint(
        tmp_path / "fits", label, p.f.content_hash([identity, label]), lambda: fit
    )
    p.f.checkpoint(
        tmp_path / "continuations",
        label,
        p.f.content_hash([identity, label, fit]),
        lambda: {"success": False},
    )
    p.f.sealed_write(
        tmp_path / "summary.json",
        {"plan": identity, "results": {"D32": {"slower": {"success": True}}}},
    )
    with pytest.raises(ValueError, match="Different source stage"):
        p.load(tmp_path)


def test_forbid_unbounded_workers(tmp_path):
    with pytest.raises(ValueError, match="one to four"):
        p.run(tmp_path, 5)
