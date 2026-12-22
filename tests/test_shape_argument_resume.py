"""Protect prior provider calls when changing storage after a quota failure."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile

import pytest

from scripts import prompt_20b_transport as api
from scripts.shape_arguments import packets, panel, resume
from tests.test_prompt_20b_transport import packet, reply, run
from tests.test_shape_argument_packets import _respond


def test_archive_checked_before_merge(tmp_path):
    root = tmp_path / "local"
    other = tmp_path / "remote"
    for d in root, other:
        api.prepare(d, {"e00": packet(), "e01": packet()})
    run(other, lambda _, body: reply(body))

    def payload(extra=False):
        f = io.BytesIO()
        with tarfile.open(fileobj=f, mode="w:gz") as t:
            t.add(other / "generate-responses", arcname="generate-responses")
            if extra:
                t.addfile(tarfile.TarInfo("../escape"))
        return f.getvalue()

    with pytest.raises(ValueError, match="Unexpected"):
        resume.restore(root, payload(True))
    assert not (root / "generate-responses" / "e00.json").exists()
    for _ in range(2):
        assert resume.restore(root, payload()) == {"e00": "valid", "e01": "valid"}
    (root / "generate-responses" / "e00.json").write_text("{}")
    with pytest.raises(ValueError, match="Conflicting"):
        resume.restore(root, payload())
    script = resume.command(root, 123)
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert "FAILED" in script and 'mkdir "$new"' in script
    assert "diff -qr" in script and "--no-requeue" in script


def test_pending_blocks_but_reservation_consumes_slots(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "N", 2)
    packets.freeze(tmp_path)
    with pytest.raises(ValueError, match="Incomplete"):
        resume.records(tmp_path)
    for slug, _ in packets.assignment():
        run(tmp_path / slug / "20b", _respond)
    assert resume.records(tmp_path) == packets.read(tmp_path, replies=True)
    slug, labels = next(packets.assignment())
    path = tmp_path / slug / "20b" / "generate-responses" / "e00.json"
    old = json.loads(path.read_text())
    old["status"] = "reserved"
    path.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="Ambiguous"):
        resume.records(tmp_path)
    for key in ("seconds", "response", "response_sha256"):
        old.pop(key)
    path.write_text(json.dumps(old))
    run(tmp_path / slug / "20b", lambda *_: pytest.fail("Repeated call"))
    _, rows = resume.records(tmp_path)
    receipt = rows[labels["e00"]["case"]]["draws"]["0"]
    assert receipt["forms"] == [] and receipt["seconds"] is None
    assert receipt["status"] == "reserved"
