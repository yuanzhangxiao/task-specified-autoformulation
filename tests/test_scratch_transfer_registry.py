"""Synthetic intake only. No service, actual study packets, or future curves."""

import json
from pathlib import Path

import pytest

from scripts.discovery_llm import protocol as p
from scripts.function_comparison import batch
from scripts.model_discovery import inputs
from scripts.scratch_transfer import registry
from tests.test_function_revision_loop import extra_signal, packet_at


def prepare(base, signal=False):
    public = base / "public" / "box"
    demo = [extra_signal(i) for i in range(6)] if signal else None
    packet, request = map(Path, packet_at(public, examples=demo))
    files = inputs.files(packet)
    item = {
        "id": "box",
        "packet": packet.relative_to(base).as_posix(),
        "request": request.relative_to(base).as_posix(),
        "schedules": "held/box/schedules.json",
        "files": files,
        "sha256": {
            "packet": registry.compact_hash(files),
            "request": p.sha(request),
            "schedules": "0" * 64,
        },
    }
    return item


def write_manifest(base, *items):
    f = base / "manifest.json"
    f.write_text(json.dumps({"version": 1, "cases": items}))
    return p.sha(f)


def test_inputs_only_and_frozen_roles(tmp_path, monkeypatch):
    base, root = tmp_path / "panel", tmp_path / "study"
    monkeypatch.setattr(registry, "original_sources", lambda: {"mock": "abc"})
    task = prepare(base)
    pin = write_manifest(base, task)
    done = registry.register(base, root, pin)
    assert done == registry.register(base, root, pin)
    assert done["requests"] == 12 and len(registry.ARMS) == 11
    assert not (base / "held").exists()
    entries, cases = registry.enrolled(base, root, done["enrollment"])
    assert list(cases) == ["box"]
    for _, model, path, digest in batch.jobs(
        root / "transfers/initial", done["initial"]
    ):
        assert model == registry.MODEL
        plan = p.load(path, digest)
        assert digest in entries["plans"].values() and plan["turn"] == 0
        assert "train_000" not in str(plan)
    (base / task["packet"] / "train.json").write_text("{}")
    with pytest.raises(ValueError, match="commitment"):
        registry.enrolled(base, root, done["enrollment"])


def test_no_path_traversal_substitutions_or_duplicate_systems(tmp_path):
    item = prepare(tmp_path)
    for field, bad in [
        ("id", "../x"),
        ("packet", "private/box/packet_0123456789abcdef"),
        ("request", "../request.json"),
        ("schedules", "public/box/train.json"),
    ]:
        with pytest.raises(ValueError):
            registry.public_paths(tmp_path, item | {field: bad})
    with pytest.raises(ValueError, match="Duplicate"):
        registry.cases(tmp_path, write_manifest(tmp_path, item, item))
    with pytest.raises(ValueError, match="digest"):
        registry.cases(tmp_path, "0" * 64)
    request = tmp_path / item["request"]
    request.write_bytes(p.encode(p.read(request) | {"sketches": [{}]}))
    item["sha256"]["request"] = p.sha(request)
    with pytest.raises(ValueError, match="without sketches"):
        registry.packet_identity(tmp_path, item)
