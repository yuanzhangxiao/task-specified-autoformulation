"""Failure recovery cannot consume the primary budget again or select on validation."""

import numpy as np
import pytest

from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import decide, issue, retry, score


class Engine:
    calls = 0
    forward = None

    def __call__(self, z):
        self.calls += 1
        if z[0] > -0.65:
            raise ArithmeticError("Overflow")
        return z.reshape((1, 2)), np.eye(2).reshape((1, 2, 2))


@pytest.mark.parametrize("budget", [1, 2, 5, 11, 35])
def test_retry_fails_explicitly_or_stays_in_budget(budget):
    out = retry.optimize(Engine(), np.array([[-0.8, 0.12]]), np.ones((1, 2)), budget)
    assert out["calls"] <= budget
    assert out["trace"][0]["loss"] is None
    assert (out["params"] is None) == (budget == 1)
    if budget == 35:
        assert out["loss"] < 1e-12


def test_reject_one_bad_step_without_discarding_valid_start():
    class Wall(Engine):
        def __call__(self, z):
            self.calls += 1
            if z[0] > -0.25:
                raise ArithmeticError("Too large")
            return z.reshape((1, 2)), np.eye(2).reshape((1, 2, 2))

    out = retry.optimize(Wall(), np.array([[0.6, 0.0]]), np.ones((1, 2)), 18)
    assert any(p["loss"] is None for p in out["trace"][1:])
    assert out["loss"] < out["trace"][0]["loss"] and out["calls"] <= 18


def test_failures_are_retained_and_params_checked(monkeypatch):
    monkeypatch.setattr(
        issue.forecast,
        "schedules",
        lambda method: ({ids.DIGEST: "idx"}, {}, {"foo": []}, None),
    )
    item = {"params": [1.0, 0.1], "fit_nmse": 0.5}
    data = (
        {"keys": {"k": {"a": "A"}}},
        {"tasks": {"signal": {"binding": {"public": "foo"}}}},
        {"k": {"case": "signal"}},
        {},
        {},
        {"k": {"a": 1, "b": 2}},
        {
            "k": {
                "a": {"optimum": item, "fitted": {"params": [1.0, 0.1]}},
                "b": {"optimum": None},
            }
        },
    )
    assert list(issue.roster(data)[2]["k"]) == ["a"]
    item["params"] = [1, 0]
    with pytest.raises(ValueError, match=r"parameters|coefficients"):
        issue.roster(data)
    with pytest.raises(ValueError, match="Training"):
        decide.route({}, None, None, None, {"split": "val"}, [], {})
    base = {"warnings": [], "nmse": 0.1}
    assert score.delta(base, base | {"warnings": ["failed"]})["status"] == "unscored"
    assert score.delta(base, base | {"nmse": 0.0999})["practical"] == "tie"
    assert score.delta(base, base | {"nmse": 0.0999})["status"] == "lower"
