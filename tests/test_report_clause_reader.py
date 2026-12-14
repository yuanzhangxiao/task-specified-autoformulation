"""Verify paired reporting without an endpoint or benchmark release."""

from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import prompt_20b_transport, report_clause_reader


def _fixture(root: Path, *, old: bool, mismatch: str = "") -> None:
    keys = ["demo/original", "demo/independent"]
    call = {
        "messages": [{"role": "user", "content": "Check <script>prompt</script>"}],
        "schema": {"type": "object"},
    }
    plan = prompt_20b_transport.prepare(root / "extract", {"p00": call, "p01": call})
    index = sealed_write(
        root / "extract" / "index.json",
        {
            "requests": plan["sha256"],
            "tasks": {
                key: {"calls": {"request": f"p{i:02}"}} for i, key in enumerate(keys)
            },
        },
    )
    evidence = {
        "inputs": {
            "x": {"value": "required", "evidence": "L1", "quote": "Drive <y> with x"}
        }
    }
    row = {
        "text": "changed" if mismatch == "text" else "wording",
        "raw": {"request": "<script>reply</script>"},
        "decision": {"evidence": evidence},
        "clauses": {"L1": "Drive <y> with x"},
    }
    frozen = sealed_write(
        root / "interpretations.json",
        {
            "indices": {
                "extract": "changed"
                if mismatch == "index"
                else index["artifact_sha256"]
            },
            "tasks": dict.fromkeys(keys, row),
            "usage": {
                "extract": {
                    "p00": {"status": "valid", "usage": {"total_tokens": 12345}},
                    "p01": {"status": "invalid"},
                },
                "resolve": {},
            },
        },
    )
    score = {
        "expected": 1,
        "correct": 0 if old else 1,
        "returned": 0 if old else 1,
        "exact": not old,
        "expanded_exact": not old,
        "additional": {},
        "inputs": {"x": True},
        "init": True,
        "candidate": False,
        "rule_accepted": False,
        "status": "unsupported",
        "missing": [{"kind": "path"}] if old else [],
        "extra": [],
        "without_baseline": not old,
        "label": {"role": "different" if mismatch == "label" else "path"},
    }
    sealed_write(
        root / "comparison.json",
        {
            "readings": "changed"
            if mismatch == "readings"
            else frozen["artifact_sha256"],
            "tasks": dict.fromkeys(keys, score),
        },
    )


def test_paired_report(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    _fixture(old, old=True)
    _fixture(new, old=False)
    html = report_clause_reader.render(new, old).read_text()
    assert "from 0 to 2 of 2" in html
    assert "1/1 (100%)" in html and "12,345" in html
    assert "Drive &lt;y&gt; with x" in html
    assert "&lt;script&gt;prompt" in html and "&lt;script&gt;reply" in html
    assert "<script>" not in html
    assert html == report_clause_reader.render(new, old).read_text()


@pytest.mark.parametrize("field", ["label", "text", "readings", "index"])
def test_refuse_incomparable_reports(tmp_path, field):
    new, old = tmp_path / "new", tmp_path / "old"
    _fixture(old, old=True)
    _fixture(new, old=False, mismatch=field)
    with pytest.raises(ValueError, match=r"changed|Mismatched"):
        report_clause_reader.render(new, old)
    assert not (new / "REPORT.html").exists()


def test_match_can_lack_support(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_read

    new, old = tmp_path / "new", tmp_path / "old"
    _fixture(old, old=True)
    _fixture(new, old=False)
    frozen = sealed_read(new / "interpretations.json")
    sealed_write(
        new / "citations.json",
        {
            "readings": frozen["artifact_sha256"],
            "tasks": {
                k: {"extracted": {"path": True}, "cited": {"inputs.x": False}}
                for k in frozen["tasks"]
            },
        },
    )
    html = report_clause_reader.render(new, old).read_text()
    assert "0 matched all fields" in html and "inputs.x" in html
