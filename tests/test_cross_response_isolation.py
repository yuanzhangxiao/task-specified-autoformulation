"""Even numerically silent edits to other output equations must fail the strict arm."""

from copy import deepcopy

import pytest

from scripts.cross_response import isolation, structure
from tests.test_cross_response_projection import controls


def test_exact_guard_rejects_numerical_and_structural_changes():
    m, rows = controls()
    exact = {"max_abs_change": {"position": 0.0}}
    pair = {"target": "angle"}
    extension = structure.expand(m, rows, pair, "drive", "filtered", 4.0)
    assert isolation.verify(m, extension, exact, "angle")["passed"]
    assert not isolation.unchanged_except(m, extension, ["k"])
    assert not isolation.verify(m, extension, {}, "angle")["passed"]
    assert not isolation.verify(
        m, extension, {"max_abs_change": {"position": 1e-12}}, "angle"
    )["passed"]
    assert not isolation.verify(
        m, extension, {"max_abs_change": {"angle": 0.0}}, "position"
    )["passed"]
    private = structure.isolated(m, rows, "angle")
    for k in ("k", "h"):
        changed = structure.bind(
            m, m["spec"], m["fit"]["parameters"] | {k: 3.0}, "coefficient"
        )
        assert isolation.unchanged_except(m, changed, private) == (k == "k")
        assert isolation.verify(m, changed, exact, "angle")["passed"] == (k == "k")
    with pytest.raises(ValueError, match="Different outputs"):
        isolation.verify(m, extension, exact, "unknown")


def test_protected_initial_path_follows_hidden_state_and_unexcited_coefficient():
    m, rows = controls()
    child = structure.expand(m, rows, {"target": "position"}, "drive", "filtered", 1.0)
    # A zero gain at this parameter point does not remove the hidden ancestry.
    params = child["fit"]["parameters"]
    n = child["spec"]["revision"]["free"][0]
    changed = structure.bind(child, child["spec"], params | {n: 1.0}, "newrate")
    assert isolation.signature(child, "position") != isolation.signature(
        changed, "position"
    )
    assert isolation.signature(child, "angle") == isolation.signature(changed, "angle")
    item = {
        "audit": {"eligible": True, "reasons": [], "max_abs_change": {"position": 0.0}},
        "model": changed,
    }
    old = deepcopy(item)
    assert not isolation.record(child, item, "angle")["audit"]["eligible"]
    assert item == old
