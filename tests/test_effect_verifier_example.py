"""Check the published analytical illustration through the delivery interface."""

from copy import deepcopy

import pytest

from scripts.effect_verifier import example, pipeline


def test_same_forecast_but_only_one_appropriate_endorsement():
    results = example.demo()
    a, b = results["additional_paths_allowed"], results["exclusive"]
    assert a["forecast"]["supported"] and not b["forecast"]["supported"]
    assert a["forecast"]["loss"] == b["forecast"]["loss"] < 1e-12
    for name in ("negative_relay", "opposition", "higher_level"):
        fact = a["checks"][name]
        assert fact["status"] == "consistent" and fact["basis"] == "analytic"
        assert fact == b["checks"][name]
    assert not a["checks"]["exclusive_relay"]["veto"]
    assert b["checks"]["exclusive_relay"]["veto"]


def test_refuse_a_modified_training_receipt():
    task = example.task()
    rows, pool = example.fitted(task)
    damaged = deepcopy(pool)
    damaged["step"]["result"]["loss"] = 0.7
    with pytest.raises(ValueError):
        pipeline.assess_pool(task, rows, example.supplied(task, False), damaged)
