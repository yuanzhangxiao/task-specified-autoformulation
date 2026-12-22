"""Model-only alternative delivery must reproduce every output, including failures."""

from copy import deepcopy
from hashlib import sha256

import pytest

from scripts.protected_rehearsal import audit, joint_export, report
from tests.test_protected_rehearsal_audit import solved


def test_archive_checks_every_event_separately(tmp_path, monkeypatch):
    args = solved(tmp_path, monkeypatch, "direct")
    case = audit.assess(*args)
    rows, given = args[2], args[5]
    expected = case["reports"]["final"]
    summary = joint_export.verify(rows, given, expected, case["scales"])
    assert summary["events"] == len(rows)
    assert summary["max_error_gap"] < 1e-10
    with pytest.raises(ValueError, match="Incomplete"):
        joint_export.verify(rows, given[:-1], expected, case["scales"])
    altered = deepcopy(given)
    altered[0]["fallback"] = True
    with pytest.raises(ValueError, match="fallback"):
        joint_export.verify(rows, altered, expected, case["scales"])
    altered[0]["fallback"] = False
    altered[0]["predicted"]["height"][1] += 0.12
    with pytest.raises(ArithmeticError, match="differ"):
        joint_export.verify(rows, altered, expected, case["scales"])


def test_archive_rejects_invalid_workers_before_writing(tmp_path):
    with pytest.raises(ValueError, match="worker"):
        joint_export.export(tmp_path, tmp_path, -1)


def test_joint_archive_does_not_replace_primary_or_accept_wrong_scores(
    tmp_path, monkeypatch
):
    folder = tmp_path / joint_export.FOLDER
    assert report._joint_models(tmp_path, {}) == {}
    folder.mkdir()
    (folder / "MODELS.zip").write_bytes(b"alternate")
    row = {"mean": 0.1, "max_error_gap": 0}
    checked = {
        "events": 1,
        "models": 1,
        "tasks": {"case": row},
        "archive": sha256(b"alternate").hexdigest(),
    }
    monkeypatch.setattr(joint_export, "read", lambda *_: checked)
    data = {
        "sources": {},
        "joint": {"choices": {"case": {"nmse": 0.1}}},
        "events": 1,
        "variants": 1,
    }
    assert report._joint_models(tmp_path, data) == {"JOINT_MODELS.zip": b"alternate"}
    row["mean"] = 0.2
    with pytest.raises(ValueError, match="coverage mismatch"):
        report._joint_models(tmp_path, data)
    row["mean"] = 0.1
    (folder / "MODELS.zip").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="changed during"):
        report._joint_models(tmp_path, data)
