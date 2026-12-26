"""A delayed intermediate needs a stronger observation than an input effect."""

from copy import deepcopy

from scripts.efficient_assessment.witnesses import diagnostic
from tests.test_rivals_grammar import problem


def test_reversal_response_and_ambiguity_are_distinct():
    t = problem(["a"], ["z"], [{"kind": "delayed_path", "source": "a", "target": "z"}])

    def row(i, x, y):
        return {
            "trajectory_id": f"train_{i}",
            "time": [0.0, 1.0, 2.0, 3.0, 4.0],
            "inputs": {"a": x},
            "targets": {"z": y},
            "covariates": {},
            "auxiliaries": {},
        }

    rows = [
        row(0, [0.0] * 5, [1.0] * 5),
        row(1, [0.0, 1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 3.0, 2.0, 2.0]),
    ]
    s = diagnostic(t, rows)["assessment"]
    assert s["components"]["use/a"]["decision"] == "support"
    assert s["whole"] == "unresolved"
    rows[1]["targets"]["z"][-1] = 0.0
    r = diagnostic(t, rows)
    assert r["assessment"]["whole"] == "support"
    assert (
        max(
            w["minimum_worst_error"]
            for w in r["witnesses"]
            if w["kind"] == "order_reversal"
        )
        == 0.5
    )
    ambiguous = deepcopy(rows)
    for v in ambiguous:
        v["inputs"]["b"] = v["inputs"]["a"]
    both = problem(
        ["a", "b"], ["z"], [{"kind": "delayed_path", "source": "a", "target": "z"}]
    )
    assert diagnostic(both, ambiguous)["assessment"]["whole"] == "unresolved"
