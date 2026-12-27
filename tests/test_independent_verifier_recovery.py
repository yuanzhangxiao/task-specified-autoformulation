"""Keep scientific outcomes, observed evidence and simulated behavior separate."""

import numpy as np
import pytest

from scripts.independent_verifier import measurement, recovery, training
from tests.test_controlled_recovery import rows
from tests.test_feedback_paths_campaign import brief


def test_scope_matches_only_declared_bindings_by_role():
    req = {"source": "u8", "target": "y2", "kind": "adaptation", "role": "required"}
    scope = {
        "checks": [
            req | {"role": "forbidden"},
            req | {"kind": "opposition"},
            req | {"source": "u2", "role": "optional"},
            req,
            req,
        ]
    }
    assert recovery.clauses(scope) == [("u8", "y2")]
    assert recovery.reproduce([0, 1, -1], [-1, 0, -1], False) == {
        "simulated_directions": [-1, 0, -1],
        "reproduced": 1,
        "missing": 1,
        "contrary": 1,
        "all": False,
    }
    assert not recovery.reproduce([], [], False)["all"]
    assert not recovery.reproduce([1], [1], True)["all"]
    assert recovery.reproduce([-1], [-1], False)["all"]
    with pytest.raises(ValueError):
        recovery.reproduce([1, 1], [1], False)


def test_qualitative_control_does_not_grant_a_mechanism(monkeypatch):
    raw = rows()
    for i, r in enumerate(raw):
        r.update(trajectory_id=f"train_{i}", covariates={})
    t = training.Training.prepare(brief(), raw)
    pairs, excluded = measurement.matched(t, "u1")
    c = recovery.Case("k", "u1", "y1", 0, pairs, excluded, t)
    assert c.size == 0
    assert c.old_count() == 1
    y = np.array([[r["targets"]["position"]] for r in raw])
    monkeypatch.setattr(recovery.figures, "fitted", lambda training, record: y)
    test = {
        "kind": "adaptation",
        "role": "required",
        "status": "unresolved",
        "basis": "graph",
        "source": "u1",
        "target": "y1",
    }
    current = {"choice": {"key": "x"}, "status": "provisional"}
    archive = {
        "models": {"x": {"cases": {"effects": {"checks": [test]}}}},
        "selection": {"effects": {"complete": {"scientific_first": current}}},
    }
    result = recovery.evaluate(c, archive, {"x": {}}, 0)
    assert result["eligible"]["x"]["all"]
    assert result["eligible"]["x"]["registered"] == "unresolved"
    assert result["status"] == current["status"] == "provisional"
    with pytest.raises(ValueError, match="Unmatched"):
        recovery.evaluate(
            recovery.Case("k", "u2", "y1", 0, pairs, excluded, t), archive, {"x": {}}, 0
        )
