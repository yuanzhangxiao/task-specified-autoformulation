"""The deployable policy uses the same prefix without running comparative repairs."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.coupled_revision import protocol
from scripts.graph_release import locks
from scripts.protected_rehearsal import connected, joint, response, run, search
from tests.test_protected_rehearsal_audit import solved


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_joint_without_competing_search(tmp_path, monkeypatch, kind):
    earlier, followup, fresh = (tmp_path / k for k in ("primary", "secondary", "new"))
    for path in (earlier, followup, fresh):
        path.mkdir()
    record, _, _, study, _, _, proof = solved(earlier, monkeypatch, kind)
    first = joint.prefix(locks.plain(record | {"receipts": run.receipts(earlier)}))
    job = search.Search(study, followup, "followup", first["grid"])
    reference = joint.apply(job, proof, first, earlier)

    def unused(*args):
        raise AssertionError("The independent runner used another response fit")

    monkeypatch.setattr(response, "recover", unused)
    monkeypatch.setattr(run, "load", unused)
    monkeypatch.setattr(joint, "read", unused)
    selected = connected.select(study, proof, fresh, "new")
    assert locks.plain(selected["result"]) == locks.plain(reference)
    assert selected["prefix"]["profiles"] == first["profiles"]
    assert set(selected["prefix"]["receipts"]) == set(first["receipts"])
    before = run.receipts(fresh)
    monkeypatch.setattr(search, "origin", unused)
    assert locks.plain(connected.select(study, proof, fresh, "new")) == locks.plain(
        selected
    )
    assert run.receipts(fresh) == before
    with pytest.raises(ValueError, match=r"plan|checkpoint"):
        connected.select(study, proof, fresh, "different")


def test_unresolved_grid_retains_original(tmp_path):
    class Unresolved:
        def grid(self):
            raise ArithmeticError("unresolved")

    assert connected.select(Unresolved(), {}, tmp_path, "x") == {
        "result": None,
        "reason": "unresolved",
    }


def test_resume_checks_the_committed_decision(tmp_path, monkeypatch):
    ref = {"public": "a" * 64}
    args = (tmp_path, tmp_path, tmp_path, "arbitrary", ref, "plan")
    monkeypatch.setattr(run, "case", lambda *a: ({}, [], {}, None))
    monkeypatch.setattr(connected.evidence, "audit", lambda *a: {"path": 1})
    data, _ = connected._decision(*args)
    assert data["result"] is None
    assert data["reason"] == "unavailable_equation_adapter"
    assert connected._decision(*args)[0] == data
    folder, _ = protocol.assignment(tmp_path, "plan", ref)
    sealed_write(folder / "added.json", {"new": True})
    with pytest.raises(ValueError, match="receipts"):
        connected._decision(*args)


def test_connected_public_cohort_and_source_must_match(tmp_path, monkeypatch):
    public = tmp_path / "public"
    (public / "trial").mkdir(parents=True)
    row = {"trial": {}}
    monkeypatch.setattr(run, "settings", lambda *_: (row, {"inputs": "a"}))
    model = {"artifact_sha256": "b", "tasks": deepcopy(row)}
    monkeypatch.setattr(connected.parents, "manifest", lambda *_: model)
    monkeypatch.setattr(connected.cold, "check_plan", lambda *a: "pin")
    monkeypatch.setattr(connected.assemble, "identity", lambda: {})
    monkeypatch.setattr(connected.assemble, "index", lambda *_: {"plan": "pin"})
    assert connected.settings(tmp_path, public)[2] == {"archive": "b", "inputs": "a"}
    (public / "extra").mkdir()
    with pytest.raises(ValueError, match="roster"):
        connected.settings(tmp_path, public)


def test_connected_destination_must_be_separate(tmp_path):
    with pytest.raises(ValueError, match="worker"):
        connected.rehearse(tmp_path, tmp_path, 0)
    with pytest.raises(ValueError, match="separate"):
        connected.rehearse(tmp_path, tmp_path / "connected" / "public", 1)


def test_unrevised_replay_uses_snapshot_and_sealed_decision(tmp_path):
    ref = {"public": "d" * 64}
    folder, key = protocol.assignment(tmp_path, "run", ref)
    value = sealed_write(
        folder / "decision.json",
        {"result": None, "reason": "unsupported", "key": key, "receipts": {}},
    )
    model = sealed_write(
        tmp_path / "unpacked" / ref["public"] / "selection.json",
        {"revision": value["artifact_sha256"], "scales": {"depth": 2.0}},
    )
    row = {"trajectory_id": "event", "targets": {"depth": [2.0, 3.0]}}
    original = {"depth": [2.0, 2.0]}
    emitted = {"predicted": original, "fallback": False}
    spec = {"selection": model["artifact_sha256"]}
    args = (tmp_path, "run", spec, ref, [row], [original])
    score = connected._check(*args, [emitted])
    assert score["outcome"] == "unchanged"
    assert score["reason"] == "unsupported"
    assert score["mean"] == 0.25
    with pytest.raises(ArithmeticError, match="differ"):
        connected._check(*args, [emitted | {"predicted": row["targets"]}])
    with pytest.raises(ValueError, match="Swapped"):
        connected._check(tmp_path, "other", *args[2:], [emitted])
    spec["selection"] = "unrelated"
    with pytest.raises(ValueError, match="Different archived"):
        connected._check(*args, [emitted])
