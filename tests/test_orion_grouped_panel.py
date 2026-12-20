"""Synthetic-only checks of the four stages, including both kinds of abstention."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_extrapolation import train
from scripts.graph_release import locks
from scripts.orion_grouped import choice, cold, panel


def packet(tmp_path, n=8):
    p = tmp_path / "different_labels"
    p.mkdir()
    (p / "proposer_prompt.txt").write_text("""Required mechanisms:
- Input memory, sustained coupling and nonlinear feedback to the output.

Target channels:
- dial(t): observed output
Declared external inputs:
- wire(t): supplied
Supplied auxiliaries:
- none
Use a common hidden start, measured initial target and piecewise-linear inputs.
""")
    t = np.linspace(0.0, 9, 50)
    rows = [
        {
            "time": t.tolist(),
            "trajectory_id": f"train_{i:03d}",
            "inputs": {"wire": ((i + 1) * np.clip(t, 0, 1)).tolist()},
            "targets": {"dial": (np.sin(3 * t) + 0.01 * i).tolist()},
            "auxiliaries": {},
            "covariates": {},
        }
        for i in range(n)
    ]
    (p / "train.json").write_text(json.dumps({"name": "train", "rows": rows}))
    return p, rows


def dummy(estimate):
    return {
        "receipt": "synthetic",
        "model": {
            "optimizer": {
                "selection": {
                    "risk": estimate,
                    "nmse": estimate,
                    "command_change": 0,
                    "plateau_penalty": 0,
                }
            }
        },
    }


def test_missing_inner_evidence_is_visible_and_not_treated_as_nested(tmp_path):
    p, rows = packet(tmp_path)
    text = (p / "proposer_prompt.txt").read_text()
    for r in rows[1:]:
        r["targets"]["dial"] = r["time"]
    s, work = cold.scope(text, rows)
    assert "fallback" in s and not work and s["mode"] == "segment"
    fits = {"v3": dummy(0.1), "v4": dummy(0.2)}
    out = choice.decide(rows, s, {}, fits)
    assert out["fallback"] and out["selection"]["nested"] is None
    assert out["choices"]["nested"] == out["choices"]["risk"] == "v3"
    with pytest.raises(ValueError, match="Unexpected inner"):
        choice.decide(rows, s, {"anything": 1}, fits)
    fits["v3"]["model"] = {"failure": "ineligible"}
    assert choice.decide(rows, s, {}, fits)["choices"]["nested"] == "v4"
    fits["v4"]["model"] = {"failure": "ineligible"}
    assert choice.decide(rows, s, {}, fits)["choices"]["nested"] is None
    assert "excluded" in cold.scope(text + "\nwire cannot affect dial.", rows)[0]


def test_cohorts_have_no_prediction_access_before_decisions(tmp_path, monkeypatch):
    p, rows = packet(tmp_path)
    paths = [p]
    parent, root, inner, supplement = [
        tmp_path / d for d in ("parent", "panel", "inner", "supplement")
    ]
    train.plan(parent, paths, 2)
    args = root, inner, parent, supplement, paths
    with pytest.raises(ValueError, match="packet list"):
        cold.config(parent, [])
    with pytest.raises(ValueError, match="separate"):
        cold.run(parent, parent, paths, 1)
    with pytest.raises(FileNotFoundError):
        panel.run("inner", *args)

    # The numerical optimizer and history checks are exercised independently.
    # Use deterministic endpoints here so a failure or a future label in a
    # forecast request would be visible without a long solver test.
    full = {"v3": dummy(0.1), "v4": dummy(0.2)}

    def inner_records(root, schema, work):
        assert len(schema["scopes"]) == 2 and len(work) == 6
        return "cold", dict.fromkeys(work, full)

    monkeypatch.setattr(choice, "inner", inner_records)
    monkeypatch.setattr(choice, "verify_sources", lambda *a: ({}, {}))
    monkeypatch.setattr(choice, "outer", lambda *a: full)

    def fake(item, request, family):
        assert "targets" not in request
        ((name, initial),) = request["initial"].items()
        if name == "dial":
            assert (root / "decisions.json").exists()
        t = np.asarray(request["time"])
        return {name: (initial + (np.sin(3 * t) if family == "v4" else 0 * t)).tolist()}

    def replay(item, request, *, inhibitor):
        assert (root / "predictions.json").exists()
        return fake(item, request, "v4" if inhibitor else "v3")

    monkeypatch.setattr(panel.model, "issue", fake)
    monkeypatch.setattr(panel.replay, "loop", replay)
    with pytest.raises(FileNotFoundError):
        panel.run("select", *args)
    recorded = panel.run("inner", *args)
    assert len(recorded["predictions"]) == 2
    with pytest.raises(FileNotFoundError):
        panel.run("freeze", *args)
    chosen = panel.run("select", *args)
    for report in chosen["records"].values():
        assert report["choices"]["nested"] == "v4"
        assert report["choices"]["risk"] == "v3"
        assert report["fallback"] is None
    with pytest.raises(FileNotFoundError):
        panel.run("score", *args)
    frozen = panel.run("freeze", *args)
    assert frozen["decisions"] == chosen["artifact_sha256"]
    score = panel.run("score", *args)
    assert score == panel.run("score", *args)
    summary = score["cases"][p.name]["summary"]
    assert summary["nested"]["scored"] == len(rows)
    assert summary["nested"]["mean"] < 1e-25
    assert summary["risk"]["mean"] > 0
    saved = root / "predictions.json"
    saved.write_text(saved.read_text().replace("predicted", "tamper"))
    with pytest.raises(ValueError, match="digest differs"):
        panel.run("score", *args)


def test_no_cross_role_or_source_record_substitution(tmp_path):
    p, rows = packet(tmp_path)
    parent = tmp_path / "parent"
    train.plan(parent, [p], 2)
    altered = deepcopy(rows)
    altered[2]["targets"]["dial"][4] += 2
    (p / "train.json").write_text(json.dumps({"name": "train", "rows": altered}))
    with pytest.raises(ValueError, match="Fitting inputs"):
        cold.config(parent, [p])
    key = content_hash(rows)
    root = tmp_path / "empty"
    root.mkdir()
    pin = locks.pin(root, {}, cold.identity())
    sealed_write(
        root / "complete.json", {"plan": pin, "records": {key: {"v3": "only"}}}
    )
    with pytest.raises(ValueError, match="missing alternative"):
        choice.inner(root, {}, {key: rows})


def test_training_only_source_readers(tmp_path, monkeypatch):
    _, rows = packet(tmp_path)
    base = tmp_path / "base"
    tag = "test/group"
    both = {"v3": dummy(0.1), "v4": dummy(0.2)}
    monkeypatch.setattr(cold, "read", lambda p, rows, a: both[a])
    sealed_write(
        base / tag / "panel/decision.json",
        {"oscillator": "Need sustained oscillation evidence at constant command"},
    )
    other = tmp_path / "supplement"
    records = {}
    for family, kind in cold.KINDS.items():
        value = both[family]
        sealed_write(other / tag / kind / "comparison.json", {"value": value})
        records[f"{tag}/{kind}"] = content_hash(value)
    assert choice.outer(base, other, tag, rows, "segment", records) == both
    records[tag + "/cycle"] = "wrong"
    with pytest.raises(ValueError, match="supplemental"):
        choice.outer(base, other, tag, rows, "segment", records)
    rows[0]["inputs"]["wire"] = [0.0] * len(rows[0]["time"])
    with pytest.raises(ValueError, match="eligibility"):
        choice.outer(base, other, tag, rows, "segment", records)


def test_per_eligible_source_receipts_are_required(tmp_path):
    root = tmp_path / "study"
    tag = "renamed/input"
    original = sealed_write(
        root / tag / "panel/decision.json", {"public": "hash", "training_only": True}
    )
    ids = {"parent": original["artifact_sha256"], "public": "hash", "compact": "other"}
    p = locks.pin(root / tag / "selection", ids, train.policy.identity())
    wrapper = sealed_write(
        root / tag / "selection/choice.json", {"plan": p, **ids, "training_only": True}
    )
    schema = {
        "outer": "plan",
        "scopes": {tag: {"mode": "whole"}, "else/fold": {"excluded": "unsupported"}},
    }
    plans = {"renamed": {"parts": {"input": {"public": "hash"}}}}
    args = (root, None, [], schema, plans)
    assert choice.verify_sources(*args) == (
        {"base": {tag: wrapper["artifact_sha256"]}},
        {},
    )
    plans["renamed"]["parts"]["input"]["public"] = "changed"
    with pytest.raises(ValueError, match="upstream"):
        choice.verify_sources(*args)
