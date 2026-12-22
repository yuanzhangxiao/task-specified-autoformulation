"""Cheap stopping, common thresholds, fixed charges and tie resolution."""

import pytest

from scripts.feature_revision import select


def _run(policy, options, bad=False):
    groups = [{"misses": n, "term": None, "route": None} for n in (5, 4, 3, 2, 1)]
    asked = []

    def get(i, mode, objective):
        asked.append((i, mode))
        name = select.tag(i, mode, objective)
        checks = [
            {
                "violations": [],
                "gains": {"focal": count, "complete": count, "partial": count + 1},
                "nmse": 1.001,
                "cost": [int(mode == "route")],
                "rule": {"choice": name},
            }
            for count in options.get((i, mode), [])
        ]
        return {
            "tag": name,
            "objective": objective,
            "mode": mode,
            "calls": 37 if bad else 3,
            "extra": 0,
            "integrations": 3 * len(checks),
            "audits": checks,
        }

    answer = select.decide(groups, get, 1, policy)
    assert answer["work"]["calls"] == 3 * len(asked)
    return answer["selected"], asked


def test_no_edit_after_any_qualifying_refit():
    options = {(0, "term"): [4], (2, "refit"): [1], (3, "refit"): [2]}
    answer, attempts = _run("bounded", options)
    assert answer["index"] == 2 and len(attempts) == 3
    assert _run("repeated", options)[0]["index"] == 3
    assert _run("first", options)[0]["mode"] == "term"
    assert _run("strict_loss", options)[0] is None
    assert _run("ordinary", options)[0]["rule"]["choice"].startswith("ordinary")


def test_structure_requires_replication_and_complete_feature():
    q = {(1, "term"): [1], (0, "route"): [1], (4, "refit"): [1]}
    assert _run("bounded", q)[0] is None
    assert _run("single_edit", q)[0]["mode"] == "term"
    assert _run("any", q)[0]["index"] == 4
    assert _run("partial", {(0, "refit"): [0]})[0] is not None
    assert _run("bounded", {(0, "refit"): [0]})[0] is None
    assert _run("bounded", {(1, "route"): [2]})[0]["index"] == 1
    with pytest.raises(ValueError, match="budget"):
        _run("bounded", {}, bad=True)
    assert not select.passes({"violations": ["wrong sign"]}, "route", select.Rule(), 1)
