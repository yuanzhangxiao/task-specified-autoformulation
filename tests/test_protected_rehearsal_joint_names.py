"""Blind the search, including events, at both of the changed decisions."""

import pytest

from scripts.graph_release import locks
from scripts.protected_rehearsal import blind, joint, joint_names, run, search
from tests.test_protected_rehearsal_audit import solved


def test_blind_recovery_checks_equations_and_both_events(tmp_path, monkeypatch):
    dirs = [tmp_path / q for q in ("normal", "rename", "new", "repeat")]
    for folder in dirs:
        folder.mkdir()
    original, _, _, study, _, _, proof = solved(dirs[0], monkeypatch, "lag")
    original = locks.plain(original | {"receipts": run.receipts(dirs[0])})
    job = search.Search(study, dirs[2], "first", original["grid"])
    checked = locks.plain(joint.apply(job, proof, joint.prefix(original), dirs[0]))
    renamed, clauses, _ = blind.anonymize(study, proof)
    earlier = run.select(renamed, clauses, dirs[1], "other")
    data = locks.plain({"decisions": earlier, "receipts": run.receipts(dirs[1])})
    again, lookup, translated = joint_names.repeat(
        study, proof, dirs[1], data, dirs[3], "last"
    )
    after = locks.plain(again)
    result = joint_names.compare(checked, study, translated, lookup, after)
    assert all(result[k] for k in ("grid", "focus", "slots", "chosen", "outcome"))
    after["recovery"]["focus"]["on"] = "wrong"
    assert not joint_names.compare(checked, study, translated, lookup, after)["focus"]
    after["stages"]["final"]["model"]["point"][0] += 1
    assert not joint_names.compare(checked, study, translated, lookup, after)["chosen"]


def test_invalid_worker_count(tmp_path):
    with pytest.raises(ValueError, match="worker"):
        joint_names.check(tmp_path, tmp_path, 0)
