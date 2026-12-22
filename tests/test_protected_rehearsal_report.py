"""The offline page must bind all plots to sealed results and escape public text."""

import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts.protected_rehearsal import report


def test_report_escapes_data_and_cannot_embed_public_markup(monkeypatch, tmp_path):
    raw = "</script><script>prompt</script> & injector"
    payload = {"name": raw}
    page = report.page(payload)
    assert raw not in page
    block = page.split('id="data" type="application/json">', 1)[1].split(
        "</script>", 1
    )[0]
    assert "<" not in block and json.loads(block) == payload
    assert report.TOKEN not in page
    bad = tmp_path / "viewer.html"
    bad.write_text(report.TOKEN * 2)
    bad.with_suffix(".js").write_text("")
    monkeypatch.setattr(report, "VIEW", bad)
    with pytest.raises(ValueError, match="one study"):
        report.page(payload)
    bad.write_text(report.TOKEN + " __REHEARSAL_SCRIPT__")
    bad.with_suffix(".js").write_text("</ScRipT>")
    with pytest.raises(ValueError, match="script"):
        report.page(payload)


def test_bundle_stable_checksums_and_no_unlisted_files(tmp_path):
    dst = tmp_path / "group.zip"
    (tmp_path / "unrelated.json").write_bytes(b"external")
    files = {"b/file.csv": b"table", "a.html": b"page"}
    report._zip(dst, files)
    original = dst.read_bytes()
    with ZipFile(dst) as z:
        assert set(z.namelist()) == {"SHA256SUMS", *files}
        for line in z.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
    report._zip(dst, dict(reversed(files.items())))
    assert original == dst.read_bytes()
