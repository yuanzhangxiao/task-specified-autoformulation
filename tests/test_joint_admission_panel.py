"""Purely invented schedules exercise serialized single and panel transport."""

from shutil import copytree

import pytest

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths.integrate import inputs
from scripts.joint_admission import history, method, panel, release, single
from scripts.model_discovery.inputs import load
from tests.test_guarded_completion_panel import task
from tests.test_scratch_transfer_registry import prepare


def test_release_attests_each_method_and_all_waves(tmp_path, monkeypatch):
    tag = "example"
    previous = tmp_path / "legacy"
    peer = tmp_path / "schedule"
    root = tmp_path / "study"
    q = task(tmp_path / "inputs", previous, tmp_path / "wave", tag)
    prior = q["training"]["artifact"]
    monkeypatch.setattr(release, "PANELS", (tag,))
    monkeypatch.setattr(release, "PRIOR", {tag: prior})
    public = tmp_path / "inputs/public"
    params = public, previous / tag, tmp_path / "inputs/completion", root / tag, prior
    result = panel.run(*params)
    assert panel.run(*params) == result
    replay = panel.run(*params, verify=True)
    assert replay == result | {"reverse": True} and not (public / "held").exists()
    with pytest.raises(ValueError, match="digest"):
        history.roster(
            public,
            previous / tag,
            tmp_path / "inputs/completion",
            "short",
            method.version(),
        )
    for kind, value in (("fit", result), ("replay", replay)):
        (root / f"{tag}-{kind}.json").write_bytes(p.encode(value))
    receipt = release.training(root)
    assert receipt == release.training(root, verify=True)
    assert not peer.exists()
    code = method.version()
    section = {
        "training": {k: result[k] for k in ("artifact", "sha256")},
        "arms": panel.labels([0]),
        "manifest": q["manifest"],
        "batches": dict.fromkeys(release.BATCHES, q["batches"]["boundary"]),
    }
    record = {
        "method": p.digest(code),
        "protocol": code["protocol"]["PLAN"],
        "design": release.DESIGN,
        "precommit": release.PRECOMMIT,
        "registration": release.REGISTRATION,
        "panels": {tag: section},
        "phase": "schedules",
    }
    for k in release.BATCHES:
        copytree(tmp_path / "wave" / tag / "boundary", peer / tag / k)
    path = peer / "schedules-release.json"
    path.write_bytes(p.encode(record | {"registration": "wrong"}))
    with pytest.raises(ValueError, match="authority"):
        release.forecasts(root, peer, p.sha(path))
    path.write_bytes(p.encode(record))
    stamp = p.sha(path)
    key = release.forecasts(root, peer, stamp)
    assert key == release.forecasts(root, peer, stamp)
    for name in release.BATCHES:
        data = p.read(root / tag / name / "issued/lock.json")
        assert len(data["records"]) == 4 and data["arms"] == section["arms"]
    (peer / tag / release.BATCHES[-1] / "held/box/schedules.json").write_text("{}")
    with pytest.raises(ValueError):
        release.forecasts(root, peer, stamp)


def test_single_public_packet_with_replay_and_failure(tmp_path):
    item = prepare(tmp_path / "data")
    packet, request = (tmp_path / "data" / item[k] for k in ("packet", "request"))
    root = tmp_path / "solo"
    f = single.fit(packet, request, root)
    assert single.fit(packet, request, root, verify=True) == f
    assert (
        f["status"] == "complete"
        and not f["replaced"]
        and f["additional_work"]["slots"] == 0
    )
    question = {
        "packet": packet.name,
        "batch": [
            {"slot": "0", "schedule": inputs(load(packet, request).data.rows[0])}
        ],
    }
    args = packet, request, root, f["pin"]
    issued = single.predict(*args, question)
    assert issued == single.predict(*args, question, reverse=True)
    assert list(issued["delivered_by_certified_primary"]) == ["0"]
    with pytest.raises(ValueError):
        single.predict(*args, question | {"targets": []})
    with pytest.raises(ValueError):
        single.predict(packet, request, root, None, question)
    with pytest.raises(ValueError, match="disjoint"):
        panel.run(tmp_path, tmp_path, tmp_path, tmp_path, "0" * 64)
