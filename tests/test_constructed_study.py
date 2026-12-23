"""Custody smoke tests with invented release packets, independent of the blind panel."""

import json

import pytest

from scripts.constructed_assessment import study
from scripts.formal_evaluation import identity as ids
from tests.test_constructed_task import packet


def put(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(record, sort_keys=True))
    return ids.sha(path)


def mock(folder):
    members = {}
    b = {}
    for i in range(2):
        key = f"{i:024x}"
        doc = packet(query=i, memory=bool(i))
        members[key] = put(folder / "public" / (key + ".json"), doc)
        b[key] = {"y": doc["a"]["y"]}
    h = put(folder / "manifest.json", members)
    withheld = put(folder / "hidden-b.json", b)
    protocol = put(
        folder / "protocol.json",
        {
            "b": withheld,
            "count": len(members),
            "manifest": h,
            "version": "orion-constructed-1",
        },
    )
    return study.Panel(protocol, h, len(members))


def test_commit_forecasts_before_scoring_and_resume(tmp_path):
    folder, root = tmp_path / "custodian", tmp_path / "forecasts"
    panel = mock(folder)
    summary = study.run("issue", folder, root, panel=panel)
    frozen = summary["bank"]
    assert summary["count"] == 2
    assert not (folder / "b.json").exists()
    saved = next((root / "issued").glob("*.json"))
    prior = saved.read_bytes()
    saved.unlink()
    assert study.run("issue", folder, root, panel=panel) == summary
    assert prior == saved.read_bytes()
    (folder / "hidden-b.json").rename(folder / "b.json")

    def release(bank):
        return put(
            folder / "b-release.json",
            {
                "protocol": panel.protocol,
                "count": 2,
                "manifest": panel.manifest,
                "bank": bank,
                "b": ids.sha(folder / "b.json"),
            },
        )

    def assess(sha):
        return study.run(
            "assess", folder, root, panel=panel, issued=frozen, release=sha
        )

    with pytest.raises(ValueError, match="different bank"):
        assess(release("other"))
    public = release(frozen)
    first = assess(public)
    assert first["methods"] == 12
    assert first["submission"] == ids.sha(root / "submission.json")
    assert first == assess(public)
    saved.write_bytes(prior + b" ")
    with pytest.raises(ValueError, match="commitment"):
        assess(public)
    saved.write_bytes(prior)
    (folder / "b.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Changed release"):
        assess(public)


def test_reject_malformed_packet_or_wrong_stage(tmp_path):
    folder, root = tmp_path / "data", tmp_path / "analysis"
    panel = mock(folder)
    with pytest.raises(ValueError, match="external"):
        study.run("assess", folder, root, panel=panel)
    with pytest.raises(ValueError, match="separate"):
        study.run("issue", folder, folder, panel=panel)
    with pytest.raises(ValueError, match="Incomplete forecast"):
        study.bank_record(root, "foo", {"any": "other"})
    next((folder / "public").glob("*.json")).write_bytes(b"{}")
    with pytest.raises(ValueError, match="packet mismatch"):
        study.run("issue", folder, root, panel=panel)
