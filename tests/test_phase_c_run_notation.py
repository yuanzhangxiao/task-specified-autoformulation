"""Distinguish interpretation sensitivity from a decision on a fixed graph."""

from copy import deepcopy

import pytest

from scripts.phase_c_run import notation as check
from tests.test_phase_c_run_evidence import PROMPT, _events, record


def test_same_data_same_graph_in_another_notation():
    data = _events()
    before = deepcopy(data)
    m = record({"public": "id"}, True)
    m["initials"]["@z"] = {"mode": "observed_initial", "channel": "u"}
    result = check.compare(PROMPT + " Gaussian SD for y = .8.", data, m)
    assert data == before
    assert result["same_projection"] and result["same_graph_paths"]
    assert result["same_floors"]
    assert result["decisions"] == result["same_decisions"] == 20
    assert check.paths(m | {"graph_scope": "limited"}, {}) is None
    with pytest.raises(ValueError, match="Conflicting graph"):
        check.paths(m, {"u": "@z"})


def test_keep_fact_direction_and_record_reader_failures(monkeypatch):
    data = _events()
    before = check.evidence.public(PROMPT, data)
    reverse = before | {"required": [[["y", "u", "delayed_path"]]]}
    assert check.contract(before, {}) != check.contract(reverse, {})
    old = check.evidence.public

    def incomplete(text, rows):
        if text == PROMPT:
            return old(text, rows)
        return old(text, rows) | {"scope": "unparsed", "required": []}

    monkeypatch.setattr(check.evidence, "public", incomplete)
    result = check.compare(PROMPT, data, record({"public": "id"}, True))
    assert not result["same_projection"] and result["renamed"] == "unparsed"
    assert result["same_floors"] and result["same_decisions"] == result["decisions"]


def test_fail_on_overlapping_roots(tmp_path):
    with pytest.raises(ValueError, match="separate directory"):
        check.run(tmp_path / "logs", tmp_path, [])


def test_resumable_comparison_bound_to_packet_and_model(tmp_path, monkeypatch):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from tests.test_phase_c_run_suite import small

    p = tmp_path / "system"
    small(p)
    root = tmp_path / "notation"
    models = tmp_path / "models"
    key = check.cohort.manifest(root, [p])[p.name]["public"]
    snapshot = {"public": key, "decision": "expected", "order": ["example"]}
    sealed_write(
        models / "manifest.json",
        {"tasks": {p.name: snapshot}, "training_only": True},
    )

    def restore(directory, digest):
        assert digest == snapshot["decision"] and directory == models / key
        return snapshot.copy(), {"example": record(snapshot, True)}

    monkeypatch.setattr(check.decision, "load", restore)
    result = check.run(root, models, [p])
    assert result["same_graph_paths"] == result["same_floors"] == 1
    assert result["same_decisions"] == result["decisions"] > 0
    monkeypatch.setattr(check, "compare", lambda *_: pytest.fail("recomputed"))
    assert check.run(root, models, [p]) == result
    snapshot["order"] = ["changed"]
    with pytest.raises(ValueError, match="Changed model recommendation"):
        check.run(root, models, [p])
