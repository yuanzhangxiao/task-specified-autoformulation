"""Exercise public-only training, joint custody, reverse replay and failure."""

from pathlib import Path
from shutil import copytree

import pytest

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths.integrate import inputs
from scripts.graph_completion import study
from scripts.guarded_completion import method, panel, release, single
from scripts.information_revision import upstream
from scripts.model_discovery.inputs import load
from tests.test_scratch_transfer_registry import prepare, write_manifest


def task(tmp: Path, base, peer, tag):
    public = tmp / "public"
    item = prepare(public)
    packet, request = (public / item[k] for k in ("packet", "request"))
    item["sha256"]["schedules"] = p.digest(tag)
    manifest = write_manifest(public, item)
    prev = upstream.run(public, manifest, tmp / "prior")
    prev2 = study.run(public, tmp / "prior", prev["digest"], tmp / "completion")
    params = public, tmp / "completion", base / tag, prev2["artifact"]
    result = panel.run(*params)
    replay = panel.run(*params, verify=True)
    assert result | {"reverse": True} == replay
    assert not (public / "held").exists()
    assert (
        p.load(base / tag / "jobs/box/s0/case.json")["completion"]["action"]
        == "unchanged_service"
    )
    for suffix, info in zip(("fit", "replay"), (result, replay), strict=True):
        (base / (tag + "-" + suffix + ".json")).write_bytes(p.encode(info))
    batch = peer / tag / "boundary"
    copytree(public, batch)
    q = {
        "packet": packet.name,
        "batch": [
            {"slot": str(i), "schedule": inputs(r)}
            for i, r in enumerate(load(packet, request).data.rows[:4])
        ],
    }
    source = batch / item["schedules"]
    source.parent.mkdir(parents=True)
    source.write_bytes(p.encode(q))
    item["sha256"]["schedules"] = p.sha(source)
    new = write_manifest(batch, item)
    wave = {
        "manifest": new,
        "records": {
            "box": {
                "questions": p.digest(q),
                "designs": {r["slot"]: p.digest(r["schedule"]) for r in q["batch"]},
            }
        },
    }
    return {
        "training": {k: result[k] for k in ("artifact", "sha256")},
        "batches": {"boundary": wave},
        "arms": panel.labels([0]),
        "manifest": manifest,
    }


def test_join_and_issue_after_both_locks(tmp_path):
    base = tmp_path / "orders"
    peer = tmp_path / "other"
    code = method.version()
    meta = {
        "method": p.digest(code),
        "protocol": code["protocol"]["PLAN"],
        "design": release.DESIGN,
        "phase": "schedules",
        "panels": {},
    }
    for tag in release.PANELS:
        meta["panels"][tag] = task(tmp_path / tag, base, peer, tag)
    release.training(base)
    source = peer / "schedules-release.json"
    source.write_bytes(p.encode(meta))
    key = p.sha(source)
    with pytest.raises(ValueError, match="release"):
        release.forecasts(base, peer, "0" * 64)
    receipt = release.forecasts(base, peer, key)
    assert release.forecasts(base, peer, key) == receipt
    assert receipt == p.sha(base / "release-forecasts.json")
    schedule = peer / "dev/boundary/held/box/schedules.json"
    schedule.write_bytes(b"{}")
    with pytest.raises(ValueError):
        release.forecasts(base, peer, key)


def test_single_replay_and_prediction(tmp_path):
    entry = prepare(tmp_path / "training")
    args = tuple(tmp_path / "training" / entry[k] for k in ("packet", "request"))
    dest = tmp_path / "fit"
    first = single.fit(*args, dest)
    assert single.fit(*args, dest, verify=True) == first
    assert first["guard"] == "unchanged_service"
    question = {
        "packet": args[0].name,
        "batch": [{"slot": "0", "schedule": inputs(load(*args).data.rows[0])}],
    }
    forecast = single.predict(*args, dest, first["pin"], question)
    assert forecast == single.predict(*args, dest, first["pin"], question, reverse=True)
    assert set(forecast["delivered_by_certified_primary"]) == {"0"}
    with pytest.raises(ValueError):
        single.predict(*args, dest, first["pin"], question | {"answers": []})
    with pytest.raises(ValueError):
        single.predict(*args, dest, None, question)
    with pytest.raises(ValueError, match="disjoint"):
        panel.run(tmp_path, tmp_path, tmp_path, "0" * 64)
