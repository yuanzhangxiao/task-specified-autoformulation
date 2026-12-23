"""Synthetic checks for the extra arm and its incremental work account."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.coupled_revision import numeric
from scripts.feature_revision import fit
from scripts.graph_release import locks
from scripts.orion_controls import extra
from scripts.phase_c_run import evidence
from scripts.protected_rehearsal import predict, run, search, wiring
from tests.test_protected_rehearsal_nominate import example


def _synthetic(monkeypatch, repeated, *, missing_route=False):
    """Use a supplied synthetic cascade and a single frozen zero-cost parent."""
    study, grid, proof, _, _ = example()
    if repeated:
        model = study.team.initial()
        team = study.team
        if missing_route:
            law = team.law
            s = law.schedules
            s[3].signals[:, 0] = s[2].signals[:, 0]
            s[3].signals[5:20, 1] = 1
            for r, event in zip(study.rows, s, strict=True):
                r["inputs"] = {
                    "u": event.signals[:, 0].tolist(),
                    "b": event.signals[:, 1].tolist(),
                }
            edge = {"driver": "b", "scale": 1.0, "port": 0, "kind": "direct"}
            team = wiring.extend(team, study.rows, edge, [1.0])
            model = wiring.convert(law, model, "direct", [1.0])
        else:
            model["point"][0] *= 1.4
        y = numeric.replay(team, model, grid["fine"]).y
        chunks = np.split(y, len(study.rows))
        for row, obs in zip(study.rows, chunks, strict=True):
            row["targets"] = {"height": obs[:, 0].tolist()}
        study = replace(
            study,
            observations=chunks,
            sd=y.std(axis=0),
            scales={"height": float(y.std())},
        )
    monkeypatch.setattr(
        predict.system.System, "load", lambda record, requests: study.team
    )
    base = search.origin(study, grid)
    report = base["review"]["report"]
    prefix = {
        "status": "assessed",
        "grid": grid,
        "stages": dict.fromkeys(("parent", "refit", "expanded", "simple"), base),
        "slots": [],
        "anchors": ["parent"],
        "receipts": {},
        "profiles": {
            "pool": [{"id": "parent", "nmse": report["nmse"], "cost": [0] * 4}]
        },
    }
    graph = evidence.audit(proof, study.record)
    result = {
        "rule": predict.rule(prefix, "simple"),
        "graph": graph,
        "report": report,
        "anchors": ["parent"],
        "equations": {},
    }
    return (
        study,
        proof,
        locks.plain({"prefix": prefix, "result": result, "original_graph": graph}),
    )


def test_refit_keeps_same_graph_and_resume_binds_entire_job(tmp_path, monkeypatch):
    study, proof, job = _synthetic(monkeypatch, True)
    origin = tmp_path / "primary"
    origin.mkdir()
    dest = tmp_path / "work"
    dest.mkdir()
    old = deepcopy(job)

    def apply(pin):
        return extra.select(study, proof, dest, pin, job, primary_folder=origin)

    result = apply("pin")
    assert job == old and not list(origin.iterdir())
    assert result["eligible"] and result["reason"] == "refit"
    assert result["status"] == "changed" and result["graph"] == job["result"]["graph"]
    assert result["details"]["incremental_cost"] == [0] * 4
    assert result["details"]["candidate_review"]["gains"]["focal"] >= 1
    assert result["report"]["nmse"] < job["result"]["report"]["nmse"]
    assert len(result["slots"]) == result["details"]["groups"] == 2
    for slot in result["slots"]:
        assert slot["mode"] == "refit" and 0 < slot["calls"] <= 36
        assert 0 <= slot["audits"] <= 3 and slot["integrations"] >= slot["audits"]
    receipts = run.receipts(dest)
    monkeypatch.setattr(fit, "attempt", lambda *args: pytest.fail("repeated fit"))
    assert result == apply("pin") and receipts == run.receipts(dest)
    with pytest.raises(ValueError, match="plan"):
        apply("changed")
    job["result"]["anchors"] = []
    with pytest.raises(ValueError, match="commitments"):
        apply("pin")


def test_isolated_miss_is_ineligible_and_preserves_rule(tmp_path, monkeypatch):
    study, proof, job = _synthetic(monkeypatch, False)
    res = extra.select(
        study, proof, tmp_path / "work", "p", job, primary_folder=tmp_path / "original"
    )
    assert not res["eligible"] and not res["slots"] and res["reason"] == "no_recurrence"
    for k in ("report", "graph", "rule"):
        assert res[k] == job["result"][k]
    assert not list(tmp_path.iterdir())


def test_recurrent_omitted_driver_requires_supported_second_stage(
    tmp_path, monkeypatch
):
    study, proof, job = _synthetic(monkeypatch, True, missing_route=True)
    dest = tmp_path / "work"
    dest.mkdir()
    res = extra.select(
        study, proof, dest, "route", job, primary_folder=tmp_path / "primary"
    )
    details = res["details"]
    assert res["reason"] == "route"
    assert all(item["mode"] == "refit" for item in res["slots"][: details["groups"]])
    assert (
        len(res["slots"])
        == details["groups"] + details["offered_terms"] + details["offered_routes"]
    )
    assert len(res["slots"]) <= details["slot_cap"]
    assert details["incremental_cost"] == [0, 1, 1, 1]
    assert details["added_coefficients"] == 1
    assert all(v["supported"] for v in details["candidate_review"]["deletion"].values())


def test_adapter_unavailable_and_source_separation(tmp_path):
    job = {
        "result": None,
        "original_graph": {"paths": "missing"},
        "reason": "unsupported",
    }
    res = extra.select(
        None, {}, tmp_path / "work", "p", job, primary_folder=tmp_path / "source"
    )
    assert (
        res["rule"] is res["report"] is None and res["graph"] == job["original_graph"]
    )
    assert not res["eligible"] and not res["slots"]
    with pytest.raises(ValueError, match="separate"):
        extra.select(None, {}, tmp_path, "p", job, primary_folder=tmp_path / "source")
    with pytest.raises(ValueError, match="Missing adapter"):
        extra.select(
            None,
            {},
            tmp_path / "work",
            "p",
            {"result": {}},
            primary_folder=tmp_path / "source",
        )
