"""Withholding is not a successful classification."""

import pytest

from scripts.mechanism_effects import controls, predict


def test_fixed_denominators():
    assert controls.score(
        [("unresolved", "x"), ("y", "unresolved"), ("a", "a"), ("x", "b")]
    ) == {"total": 4, "ungraded": 1, "right": 1, "wrong": 1, "abstain": 1}
    result = {"a": predict.one([[-1, 0], [0, -1]], [1, 1], [1, -1])}
    truth = {
        "identity": "zero",
        "initial": "zero",
        "global": "zero",
        "reason": "Equal rates",
    }
    summary = controls.evaluate(result, {"a": truth})
    assert summary["methods"]["identity"]["right"] == 1
    assert summary["baselines"]["path"]["wrong"] == 1
    assert summary["baselines"]["walks"]["abstain"] == 1
    for key in (
        {"b": truth},
        {"a": truth | {"reason": ""}},
        {"a": truth | {"global": "?"}},
    ):
        with pytest.raises(ValueError):
            controls.evaluate(result, key)
