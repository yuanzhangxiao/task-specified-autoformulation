"""Paired text, evidence and safety checks with synthetic records."""

from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.report_role_reader import render


def _case(path: Path, *, baseline: bool, mismatch: str = "") -> None:
    tasks, scores, audits = {}, {}, {}
    for variant in ("original", "independent"):
        key = "demo/" + variant
        match = variant == "original"
        tasks[key] = {
            "text": "changed" if mismatch == "text" else variant,
            "clauses": {"L1": "Use the <input>."},
            "decision": {
                "evidence": {
                    "inputs": {
                        "x": {
                            "quote": "Use the <input>.",
                            "evidence": "L1",
                            "value": "required",
                        }
                    }
                },
                "construction": {"shortlist": [] if baseline else ["a", "b"]},
            },
            "raw": {"resolve": {}},
            "corrections": ["<script>change</script>"],
            "questions": {
                "driver": {
                    "packet": {
                        "messages": [{"role": "user", "content": "Choose <one>."}],
                        "schema": {"type": "object"},
                    },
                    "answer": {"choice": "<response>"} if match else None,
                }
            },
        }
        scores[key] = {
            "label": {"field": "other" if mismatch == "label" else "path"},
            "expected": 1,
            "correct": 1,
            "returned": 2 if baseline else 1,
            "inputs": {"x": match},
            "init": True,
            "additional": {},
            "exact": match and not baseline,
            "expanded_exact": match and not baseline,
            "extra": [],
            "missing": [],
            "rule_accepted": False,
            "status": "unsupported" if baseline else "candidate",
            "candidate": not baseline and mismatch != "count",
        }
        audits[key] = {"cited": {"inputs.x": False}}
        if baseline:
            scores[key]["replay"] = {"expanded_exact": match, "returned": 1}
            tasks[key]["replay"] = {"decision": {"reply": {"replayed": True}}}
    study = sealed_write(path / "interpretations.json", {"tasks": tasks})
    digest = study["artifact_sha256"]
    sealed_write(
        path / "comparison.json",
        {"readings": "changed" if mismatch == "scores" else digest, "tasks": scores},
    )
    sealed_write(
        path / "citations.json",
        {
            "reference": "other" if mismatch == "review" else "shared",
            "readings": "changed" if mismatch == "audit" else digest,
            "tasks": audits,
        },
    )


def test_effective_baseline_and_incorrect_previews(tmp_path):
    previous, root = tmp_path / "old", tmp_path / "new"
    _case(previous, baseline=True)
    _case(root, baseline=False)
    html = render(root, previous).read_text()
    assert "from 1 to 1 of 2 texts" in html and "replayed" in html
    assert "0 matched all fields and cited" in html
    assert "Error in reading · 2 models" in html
    assert "Check citations · 2 models" in html
    assert "<script>" not in html
    for tag in ("script", "input", "one", "response"):
        assert f"&lt;{tag}&gt;" in html
    assert "null" in html and "inputs.x" in html
    assert html == render(root, previous).read_text()


@pytest.mark.parametrize(
    "field", ["scores", "text", "label", "audit", "review", "count"]
)
def test_refuse_mismatched_reports(tmp_path, field):
    previous, root = tmp_path / "old", tmp_path / "new"
    _case(previous, baseline=True)
    _case(root, baseline=False, mismatch=field)
    with pytest.raises(ValueError):
        render(root, previous)
    assert not (root / "REPORT.html").exists()


def test_show_standalone_language_controls_and_check_cohort(tmp_path):
    import json

    from autoformalism.staged_topology import content_hash
    from scripts.report_role_reader import _transfer

    cases = [{"id": "a", "text": "Require <q>."}]
    path = tmp_path / "transfer-checks.json"
    path.write_text(json.dumps({"cases": cases}))
    trial = {
        "cohort": content_hash(cases),
        "metrics": {
            "explicit_correct": [1, 1],
            "false_assertions": [0, 0],
            "complete": [1, 1],
        },
        "cases": {
            "a": {"fields": {"inputs.q": {"found": "required", "expected": "required"}}}
        },
    }
    sealed_write(tmp_path / "transfer.json", trial)
    sealed_write(tmp_path / "language/scores.json", trial)
    fragment = _transfer(tmp_path)
    assert "&lt;q&gt;" in fragment and "20B on short excerpts" in fragment
    path.write_text(json.dumps({"cases": []}))
    with pytest.raises(ValueError, match="transfer set"):
        _transfer(tmp_path)
