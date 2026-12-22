"""Separate exact numerical reproduction from agreement of aggregate errors."""

from zipfile import ZipFile

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.protected_rehearsal import detached, replication


def example(root, level=2.0, design="treatment", coefficient=-1.0):
    tag = "a" * 64
    entry = {"design": design, "predicted": {"signal": [1.0, level]}}
    base = root / tag / "base"

    def save(path, data):
        return sealed_write(path, data)["artifact_sha256"]

    model = save(base / "models/start.json", {"level": 1.0, "origin": root.name})
    rec = {
        "order": ["start"],
        "models": {"start": model},
        "public": tag,
        "design": {},
    }
    original = save(base / "recommendation.json", rec)
    choice = save(
        root / tag / "selection.json",
        {"revision": root.name, "base": original, "primary": coefficient},
    )
    spec = {
        "public": tag,
        "original": original,
        "events": 1,
        "order": ["start"],
        "selection": choice,
    }
    save(root / "manifest.json", {"plan": "study", "tasks": {"task": spec}})
    archive = root / "MODELS.zip"
    with ZipFile(archive, "w") as z:
        for path in root.rglob("*.json"):
            z.write(path, path.relative_to(root))
    save(root / "issued" / tag / "event-0.json", {"value": entry})
    check = {"events": 1, "digest": content_hash([entry]), "mean": 0.25}
    save(
        root / "verified.json",
        {
            "plan": "study",
            "archive": detached._digest(archive),
            "tasks": {"task": check},
        },
    )
    return root


def test_ignore_provenance_only_and_check_every_curve(tmp_path):
    ref = example(tmp_path / "comparison")
    other = example(tmp_path / "standalone")
    found = replication.compare(ref, other)
    assert found["different"] == []
    assert found["matching_events"] == 1
    assert set(found["matching_variants"].values()) == {1}
    changed = replication.compare(ref, example(tmp_path / "changed", level=3.0))
    assert changed["matching_events"] == 0
    assert changed["matching_variants"]["scores"] == 1
    assert changed["different"] == ["task"]
    changed = replication.compare(ref, example(tmp_path / "model", coefficient=-2.0))
    assert changed["matching_variants"]["decision"] == 0
    assert changed["matching_events"] == 1
    assert changed["different"] == ["task"]


def test_reject_a_changed_design_or_archive(tmp_path):
    ref = example(tmp_path / "ref")
    other = example(tmp_path / "other", design="untreated")
    with pytest.raises(ValueError, match="schedules"):
        replication.compare(ref, other)
    (other / "MODELS.zip").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="package"):
        replication.compare(ref, other)
