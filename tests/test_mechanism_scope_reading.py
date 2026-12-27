"""An offline provider round trip tests secrecy, binding, and resumption."""

import json
from dataclasses import replace

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from scripts.mechanism_scope import questions as q
from scripts.mechanism_scope import reading
from tests.test_feedback_paths_campaign import brief
from tests.test_mechanism_scope_questions import NAMES, TEXT, answer


def test_provider(tmp_path, monkeypatch):
    def serve(url, body):
        assert "secret-test" not in str(body)
        assert set(json.loads(body["messages"][1]["content"])) == {
            "statement",
            "property",
            "aliases",
        }
        return {
            "model": body["model"],
            "usage": {"total_tokens": 15},
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(answer("no"))},
                }
            ],
        }

    rows = [
        reading.Question(
            "blind", f"secret-test{i}", "", NAMES, TEXT, q.Probe("y1", "y1", kind)
        )
        for i, kind in enumerate(("shared_loss", "accumulation", "accumulation"))
    ]
    monkeypatch.setattr(reading, "LIMIT", 4)
    pin, groups, jobs = reading.stage(tmp_path, rows, "demo")
    assert len(groups) == 6 and len(jobs) == 2
    with delivery.use_adapter():
        for j in jobs:
            worker.run(tmp_path / "jobs" / j, "http://127.0.0.1:1234", serve)
            worker.run(tmp_path / "jobs" / j, "http://127.0.0.1:1234", None)
    for _ in range(2):
        done = reading.collect(tmp_path, rows, "demo", pin)
    checked = ids.read(tmp_path / "scope.json", done)
    assert len(checked["receipts"]) == 6
    assert [r["status"] for r in checked["rows"]] == ["required"] * 3
    with pytest.raises(ValueError, match="Changed"):
        reading.collect(tmp_path, rows, "demo", "wrong")
    with pytest.raises(ValueError, match="repeated"):
        reading.stage(tmp_path, [*rows, rows[0]], "demo")


def test_citation_filter_and_alternatives():
    b = replace(brief(), text="A. Task\n- Roll it\nB. Values\n- Other")
    r = {
        "citation": "L2",
        "source": "u1",
        "target": "y1",
        "quote": "- Roll it",
        "kind": "positive_relay",
    }
    assert {p.kind for p in reading.nominations(b, [r])["L2"]} == {
        "upstream",
        "positive_path",
        "positive_relay",
    }
    assert not reading.nominations(b, [r | {"citation": "L4", "quote": "- Other"}])[
        "L2"
    ]
    assert any(
        c.probe.kind == "exclusive_relay" for c in reading.scientific("a", b, [r])
    )
    with pytest.raises(ValueError, match="match"):
        reading.nominations(b, [r | {"quote": "wrong"}])
    with pytest.raises(ValueError):
        list(reading.checks([{"id": "secret", "expected": True}]))
