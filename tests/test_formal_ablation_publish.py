"""Cover offline viewer escaping and review integrity across CSV blocks."""

import csv
import hashlib
import io
from zipfile import ZipFile

import pytest

from scripts.formal_ablations import publish


def test_multiblock_csv_preserves_rows_and_escapes_spreadsheet_commands():
    raw = io.BytesIO()
    with ZipFile(raw, "w") as archive:
        count, digest = publish._export_rows(
            archive,
            "sample.csv",
            (
                {
                    "i": i,
                    "name": "  =bad" if i == 1024 else "two\\nwords",
                    "delta": -0.3,
                }
                for i in range(1040)
            ),
        )
    with ZipFile(raw) as archive:
        buf = archive.read("sample.csv")
        assert count == 1040 and hashlib.sha256(buf).hexdigest() == digest
        result = list(csv.DictReader(io.StringIO(buf.decode())))
        assert len(result) == count
        assert result[1024] == {"i": "1024", "name": "'  =bad", "delta": "-0.3"}


def test_wrong_columns_or_empty_stream():
    with ZipFile(io.BytesIO(), "w") as archive:
        with pytest.raises(ValueError):
            publish._export_rows(archive, "empty.csv", iter(()))
        with pytest.raises(ValueError):
            publish._export_rows(archive, "wrong.csv", iter([{"a": 1}, {"b": 2}]))


def test_operations_are_inert_text(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "ASSETS", tmp_path)
    (tmp_path / "viewer.js").write_text("")
    (tmp_path / "index.html").write_text("@STYLE@ @VIEWER@ @DATA@")
    (tmp_path / "style.css").write_text("")
    html = publish.render({"expression": "</script><script>alert(1)</script>"})
    assert "<script>" not in html and r"\u003c" in html
