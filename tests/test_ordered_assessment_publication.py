"""Checks for the independent table recount and offline publication boundary."""

import io
import json
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.formal_evaluation import identity as ids
from scripts.ordered_assessment import brief, metrics, package, report, tabulate, verify


def sample(root, monkeypatch):
    """Produce a tiny test commitment unrelated to any live results directory."""
    cases = root / "examples.json"
    cases.write_text('{"a": "test"}')
    record = ids.write(root / "summary.json", {"exports": {cases.name: ids.sha(cases)}})
    for m in (brief, report):
        monkeypatch.setattr(m, "EVIDENCE", record[ids.DIGEST])
    return cases, record


def test_consistent_publications_and_modified_examples(tmp_path, monkeypatch):
    cases, record = sample(tmp_path, monkeypatch)
    doc, examples = brief.read(tmp_path)
    assert examples == {"a": "test"}
    assert report.read(tmp_path) == (record, examples)
    raw = (tmp_path / "summary.json").read_bytes()
    assert verify.sealed(raw, brief.EVIDENCE) == doc
    cases.write_text('{"a": "changed"}')
    for reader in (report.read, brief.read):
        with pytest.raises(ValueError):
            reader(tmp_path)


def test_no_replacement_seal(tmp_path, monkeypatch):
    _, record = sample(tmp_path, monkeypatch)
    record["extra"] = True
    (tmp_path / "summary.json").write_text(json.dumps(record))
    for reader in (brief.read, report.read):
        with pytest.raises(ValueError):
            reader(tmp_path)
    with pytest.raises(ValueError, match="Altered"):
        verify.sealed(json.dumps(record).encode(), brief.EVIDENCE)


def test_only_display_the_registered_readings(tmp_path):
    sub = {"keep": ["H"]}
    example = {"submission": sub}
    row = {**example, "clauses": {"a": {"log_bf_b": 85.5}}}
    path = tmp_path / "assessed.json"
    tag = ids.write(path, {"rows": {"x": row}})[ids.DIGEST]
    assert report.clause_rows(path, tag, {"x": example}) == {"x": row["clauses"]}
    with pytest.raises(ValueError, match="different cases"):
        report.clause_rows(path, tag, {"x": {"submission": {"keep": ["N", "H"]}}})
    with pytest.raises(ValueError, match="different cases"):
        report.clause_rows(path, tag, {"y": example})


def test_embedded_payload_and_repeated_writes(tmp_path, monkeypatch):
    """The raw example string cannot become executable page content."""
    monkeypatch.setattr(report, "read", lambda _: ({}, {}))
    dangerous = "</script><i>injected</i>"
    monkeypatch.setattr(report, "payload", lambda *_: {"test": dangerous})
    out = tmp_path / "web" / "REPORT.html"
    assert report.generate(tmp_path, out) == report.generate(tmp_path, out)
    text = out.read_text()
    assert dangerous not in text
    embedded = text.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == {"test": dangerous}
    out.write_text("changed")
    with pytest.raises(ValueError, match="Evidence changed"):
        report.generate(tmp_path, out)


def test_standard_library_recount():
    grouped = [
        {"condition": "a", "id": str(i), "label": label, "d": d}
        for i, (label, d) in enumerate(zip("NCCHH", "00221", strict=True))
    ]
    raw = tabulate.flat_csv(grouped)
    expected = metrics.actions(np.array([0, 1, 1, 2, 2]), np.array([0, 0, 2, 2, 1]))

    def run(items):
        return verify.trials(
            items, ["condition"], "d", "id", "label", {("a",): {"primary": expected}}
        )

    tally = run(verify.rows(raw))[("a",)]
    assert tally == {
        "ban_power": "3/4",
        "memory_power": "1/2",
        "false": "1/5",
        "silent": "2/5",
        "single": "2/5",
    }
    with pytest.raises(ValueError, match="Duplicate system"):
        run([*grouped, grouped[0]])
    with pytest.raises(ValueError, match="matrix"):
        run(grouped[:-1])
    with pytest.raises(ValueError, match="Invalid vote"):
        run([{**grouped[0], "d": "-1"}])


def test_reproducible_zip_rejects_links_and_corruption(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    a = package.pack({"a": first, "b": second})
    assert a == package.pack({"b": second, "a": first})
    with ZipFile(io.BytesIO(a)) as z:
        assert z.namelist() == ["a", "b", "SHA256SUMS"]
        assert z.read("SHA256SUMS").splitlines()[0].decode() == ids.sha(first) + "  a"
    link = tmp_path / "link"
    link.symlink_to(first)
    with pytest.raises(ValueError):
        package.pack({"a": link})
    buf = io.BytesIO(a)
    with ZipFile(buf, "a") as z:
        z.writestr("unsigned", b"new data")
    with pytest.raises(ValueError, match="Checksum"):
        verify.verify(buf)
    traversal = package.pack({"../untouched": first})
    with pytest.raises(ValueError, match="Unsafe"):
        verify.verify(io.BytesIO(traversal))
