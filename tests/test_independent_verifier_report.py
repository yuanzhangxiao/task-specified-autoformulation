"""Offline review must preserve equations, escape user text and travel intact."""

import hashlib
import json
import zipfile

import pytest

from scripts.independent_verifier import report


def test_inert_evidence_is_lossless_and_smoke_is_opt_in():
    data = {"line": "λ & y < 3 </script><img onerror=x>@@STYLE@@ @@CODE@@"}
    page = report.render(data)
    raw = page.split('id="studyData">', 1)[1].split("</script>", 1)[0]
    assert "<" not in raw and "&" not in raw
    assert json.loads(raw) == data
    assert "PASS offline inspection" not in page
    assert "PASS offline inspection" in report.render(data, smoke=True)
    assert "https://" not in page and "http://" not in page
    assert "default-src 'none'" in page
    with pytest.raises(ValueError):
        report.safe_data({"loss": float("nan")})


def test_only_selected_evidence_is_packed_and_checksummed(tmp_path, monkeypatch):
    root = tmp_path / "result"
    reader = tmp_path / "reader"
    monkeypatch.setattr(report, "READINGS", ("spec.json",))
    for name in [
        "REPORT.html",
        "summary.json",
        "catalog.json",
        "controls.json",
        "tables/summary.csv",
        "other.txt",
    ]:
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
    reader.mkdir()
    (reader / "spec.json").write_text("{}")
    summary = {"tables": {"summary": {}}}
    digest = report.package(root, reader, summary)
    assert digest == report.package(root, reader, summary)
    with zipfile.ZipFile(root / "independent-verifier.zip") as z:
        assert "other.txt" not in z.namelist()
        assert z.read("readings/spec.json") == b"{}"
        assert z.read("tables/summary.csv") == b"tables/summary.csv"
        assert z.read("assay.json") == b"controls.json"
        assert z.testzip() is None
        lines = z.read("SHA256SUMS.txt").decode().splitlines()
        assert len(lines) == len(z.namelist()) - 1
        for line in lines:
            sha, name = line.split("  ")
            assert sha == hashlib.sha256(z.read(name)).hexdigest()

    monkeypatch.setattr(report, "READINGS", ("link.json",))
    (reader / "link.json").symlink_to(reader / "spec.json")
    with pytest.raises(ValueError, match="Linked result"):
        report.package(root, reader, summary)
    assert report.ids.sha(root / "independent-verifier.zip") == digest
