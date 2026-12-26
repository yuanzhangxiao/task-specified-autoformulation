"""Match scientific grades and avoid leaking the training choices to review."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.hypothesis_selection.policy import Candidate
from scripts.joint_construction import panel, review


def test_candidate_returns_same_cost_comparison_and_empty_grade():
    stored = Candidate("p", 0.0, (1, 5), "xy", (), ())
    assert panel.candidate(locks.plain(asdict(stored))) == stored
    assert panel.decide.label(stored, True)["supported"] is False


def test_reject_missing_or_unrelated_recovery(tmp_path):
    task = SimpleNamespace(records={"a": {ids.DIGEST: "old"}}, key="a/full")
    with pytest.raises(ValueError, match="Incomplete roster"):
        panel.endpoints(task, tmp_path, {}, "a")
    stamp = ids.write(tmp_path / task.key / "a.json", {"plan": "a", "base": "wrong"})
    with pytest.raises(ValueError, match="Different recovery"):
        panel.endpoints(task, tmp_path, {"a": stamp[ids.DIGEST]}, "a")


def test_optional_passing_candidates_are_scored_only_if_available():
    a = {"key": "a"}
    package = {
        k: {"primary": a, "reference": a, "scientific": None} for k in panel.GROUPS
    }
    package["J+"]["scientific"] = {"key": "b"}
    result = panel.policies(package, {"H": a})
    assert result["H-old"] == a
    assert result["J+/scientific"] == {"key": "b"}
    assert "H/scientific" not in result
    assert panel.MAIN + "/primary" in result


def test_independent_reader_gets_science_free_export(monkeypatch):
    monkeypatch.setattr(
        review.equations, "render", lambda *a: {"equations": ["dY/dt = U"]}
    )
    rec = {"result": {"loss": 0.17, "theta": [1], "edges": []}, "option": {"model": {}}}
    item = {
        "key": "abc/full",
        "choices": {
            "one": {"key": "q0", "grade": "supported"},
            "two": {"key": "q0", "grade": "supported"},
        },
        "packet": "x",
        "settings": {},
        "records": {"q0": rec},
    }
    book = review.anonymous(item, None, None)
    assert set(book["equations"]) == {"q0"}
    assert set(book["equations"]["q0"]) == {"render", "model", "theta", "edges"}
    assert "grade" not in str(book) and "loss" not in str(book)
