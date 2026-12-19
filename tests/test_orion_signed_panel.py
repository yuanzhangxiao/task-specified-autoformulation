"""Replay signed training complements through the public graph hook."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts import orion_signed_panel as panel
from tests.test_matched_locks import _publish
from tests.test_orion_signed import _signed


def _fixture(tmp_path, monkeypatch):
    path, prior, root = (tmp_path / s for s in ("public", "prior", "signed"))
    path.mkdir()
    (path / "proposer_prompt.txt").write_text("public")
    contract, spec, train, _ = _signed(monkeypatch)
    train.append(deepcopy(train[0]) | {"trajectory_id": "train_3"})
    _publish(path / "train.json", train)
    monkeypatch.setitem(panel.protected.POLICY, "parents", 1)
    panel.panel.locks.pin(prior, panel.panel.manifest([path]), panel.panel.code())
    return path, prior, root, contract, spec, train


def test_signed_comparison_lock_and_repeat(tmp_path, monkeypatch):
    path, prior, root, contract, spec, train = _fixture(tmp_path, monkeypatch)
    seen = []

    def constructor(request, rows, limit):
        assert request["original"] == contract and limit == 1
        seen.append([r["trajectory_id"] for r in rows])
        return {
            "candidates": [spec],
            "provenance": [{"spec_sha256": content_hash(spec)}],
        }

    monkeypatch.setattr(panel.pool, "generate", constructor)
    plan = panel.register(root, prior, [path])
    assignments = plan["cases"][path.name]["folds"]
    assert len(assignments) == 5
    with pytest.raises(FileNotFoundError):
        panel.lock(root)
    panel.worker(root)
    panel.worker(root)
    assert sorted(seen) == sorted(
        v["train"] for v in assignments.values() if "train_2" in v["train"]
    )
    with pytest.raises(FileNotFoundError):
        panel.score(root)
    frozen = panel.lock(root)
    assert len(frozen["choices"]) == 5
    report = panel.score(root)
    assert report == panel.score(root)
    events = report["cases"][path.name]["events"]
    assert sorted(r["event"] for r in events) == [r["trajectory_id"] for r in train]
    for event in events:
        if event["event"] == "train_2":
            assert event["status"] == "abstained"
        else:
            assert event["status"] == "forecast" and event["nmse"] < 1e-8
    (path / "proposer_prompt.txt").write_text("different")
    with pytest.raises(ValueError, match="Changed public"):
        panel.score(root)
    with pytest.raises(ValueError, match="public assignments"):
        panel.register(root, prior, [path])


def test_signed_comparison_cannot_override_positive_or_changed_policy(
    tmp_path, monkeypatch
):
    path, prior, root, contract, _, _ = _fixture(tmp_path, monkeypatch)
    contract["target_domains"]["y"] = "positive"
    assert not panel.register(root, prior, [path])["cases"]
    monkeypatch.setitem(panel.protected.POLICY, "calls", 15)
    with pytest.raises(ValueError, match="policy"):
        panel.register(root, prior, [path])
    with pytest.raises(ValueError, match="policy"):
        panel.worker(root)
