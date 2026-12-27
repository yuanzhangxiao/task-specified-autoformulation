"""Do not convert missing text or reviewer coverage into scientific findings."""

from dataclasses import asdict

import pytest

from scripts.effect_verifier import metrics, score
from scripts.effect_verifier.language import Atom


def record(grade, covered):
    info = {
        "covered": covered,
        "grade": grade,
        "supported": covered and grade == "supported",
    }
    return {key: dict.fromkeys(metrics.POLICIES, info) for key in ("earlier", "cases")}


def test_review_join_and_abstentions():
    fits = {
        "one": record("bypass", True),
        "two": record("supported", False),
        "three": record("supported", True),
    }
    tasks = {"k": {"models": fits}}
    labels = {"k": {"one": "a", "two": "b", "three": "c"}}
    refs = {
        ("k", "a"): {"verdict": "conflicting"},
        ("k", "b"): {"verdict": "represented"},
    }
    with pytest.raises(ValueError):
        metrics.review(tasks, labels, refs)
    refs["k", "c"] = {"verdict": "represented"}
    r = metrics.review(tasks, labels, refs)
    assert r["n"] == 3
    assert r["classes"]["represented"]["effects"]["supported"] == 1
    assert r["classes"]["represented"]["effects"]["unresolved"] == 1
    assert r["overall"]["effects"]["bypasses"] == 1
    assert r["overall"]["effects"]["conflict"] == 1


def test_proposition_recovery_includes_a_disputed_or_missing_reading():
    a = Atom("u1", "y1", "upstream")
    ref = asdict(a)
    raw = {"complete_ballots": 4, "items": [], "issues": []}
    preds = {
        "a": raw,
        "b": raw | {"items": [ref | {"role": "entailed"}]},
        "c": raw | {"issues": ["disputed"]},
        "d": raw | {"complete_ballots": 1},
    }
    rows = [{**ref, "id": k, "statement": "u1 through a memory"} for k in preds]
    labels = {
        k: {"status": name}
        for k, name in zip(
            preds, ("unstated", "required", "required", "permitted"), strict=True
        )
    }
    report = metrics.controls(preds, rows, labels)
    assert (report["correct"], report["n"]) == (2, 4)
    assert [x["role"] for x in report["rows"]] == [
        "optional",
        "required",
        "unresolved",
        "unresolved",
    ]
    with pytest.raises(ValueError):
        metrics.controls(preds, rows[:-1], labels)


def test_a_partial_label_is_never_positive():
    raw = record("supported", True)
    raw["earlier"]["direct"]["covered"] = False
    with pytest.raises(ValueError):
        metrics.total([raw])


def test_extra_groups_exclude_restarts_and_reused_tags():
    models = {
        "a": {"signature": "s1"},
        "restart": {"signature": "s1"},
        "b": {"signature": "s2"},
    }
    tasks = {"k": {"models": models}}
    old = {"k": {"a": "t1"}}
    score.compare_panels(tasks, old, {"k": {"b": "t2"}})
    for other in ({"b": "t1"}, {"restart": "t2"}):
        with pytest.raises(ValueError):
            score.compare_panels(tasks, old, {"k": other})
    with pytest.raises(ValueError):
        score.compare_panels(tasks, old, {})
