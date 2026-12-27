"""Checks on compact display copies and the portable summary."""

import base64
import hashlib
import json
import zipfile

import numpy as np
import pytest

from scripts.mechanism_effects import bundle, figure, report, verify


def test_arrays_primary_and_secondary_records_are_distinct():
    a = {"x": [1.0, -3.0, 1e-9], "event": "C"}
    p = report.arrays(a)
    assert a["x"][0] == 1.0
    np.testing.assert_allclose(np.frombuffer(base64.b64decode(p["x"]), "<f4"), a["x"])
    assert p["event"] == "C"
    with pytest.raises(ValueError):
        report.arrays([float("nan")])
    assert figure.pick(np.array([[4, -3], [34, -1], [4, -1]])) == 0


def test_csv_and_embedded_labels_are_text(monkeypatch):
    doc = {"title": "</script><script>1</script>"}
    monkeypatch.setattr(report, "payload", lambda *args: doc)
    raw = report.html({}, {}, {}, {"rivalry.png": b"x", "comparison.png": b"y"})
    assert doc["title"].encode() not in raw
    assert b"\\u003c/script>" in raw
    assert report.csv_bytes([{"label": "=2+2", "n": -42}]) == b"label,n\n'=2+2,-42\n"


def test_archive_guard_checks_both_outer_and_inner_digest(tmp_path):
    path = tmp_path / "test.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("SHA256SUMS", "0" * 64 + "  curves.json\n")
        z.writestr("curves.json", json.dumps({"ok": True}))
    with pytest.raises(ValueError, match="digest"):
        verify.unpack(path, "0" * 64)
    with pytest.raises(ValueError, match="Manifest"):
        verify.unpack(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_verified_results_never_overwrite_linked_files(tmp_path):
    q = tmp_path / "a"
    report.save(q, b"one")
    report.save(q, b"one")
    assert q.read_bytes() == b"one"
    f = tmp_path / "b"
    f.symlink_to(q)
    with pytest.raises(ValueError):
        report.save(f, b"two")


def test_bundle_reproducible_flat_and_independently_readable(tmp_path):
    files = {"b.json": b"{}", "a.txt": b"ok"}
    zipped = bundle.snapshot(files)
    assert zipped == bundle.snapshot(dict(reversed(list(files.items()))))
    file = tmp_path / "report.zip"
    file.write_bytes(zipped)
    assert verify.unpack(file, hashlib.sha256(zipped).hexdigest()) == files
    for name in ("SHA256SUMS", "../leak", "other/name", "wrong\nname"):
        with pytest.raises(ValueError, match="flat"):
            bundle.snapshot({name: b""})


def test_anonymity_totals_are_matched_to_each_review():
    entry = {
        "pairs": 1,
        "routes": 0,
        "traces": 1,
        "permuted": True,
        "mismatches": 0,
        "max_discrepancy": 1e-14,
    }
    roster = {
        "x": {"models": {"f": {"pairs": [{"decomposition": None}], "review": {}}}}
    }

    def check(row):
        return verify.labels_checked(roster, {"tasks": {"x": {"f": row}}})

    assert check(entry)["traces"] == 1
    for wrong in (
        {"pairs": 2},
        {"traces": 0},
        {"mismatches": 1},
        {"max_discrepancy": float("nan")},
    ):
        with pytest.raises(ValueError):
            check(entry | wrong)
