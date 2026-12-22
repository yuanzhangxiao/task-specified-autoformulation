"""Hold measured quantities fixed when changing the tolerance or cost cap."""

import math

import pytest

from scripts.feature_revision import sensitivity as s


def test_two_clocks_and_timing_have_same_reference_cutoff():
    assert s.size({"predicted": 1, "observed": 2}) == 1
    assert s.size({"predicted": 4, "observed": 2}) == 1
    assert math.isinf(s.size({"predicted": 0, "observed": 2}))
    assert s.size({"predicted": 12, "observed": 11, "tolerance": 2}) == 0.5

    def trace(pred):
        return {
            "shapes": [
                {
                    "row": 0,
                    "output": 0,
                    "tests": {
                        "low_time": {
                            "predicted": pred,
                            "observed": 10,
                            "tolerance": 2,
                            "ok": pred <= 12,
                        }
                    },
                }
            ]
        }

    q = s.margins(trace(14), trace(12))
    assert q["1.0"]["gained"] == 1 and q["0.9"]["gained"] == 0
    with pytest.raises(ValueError, match="multiplier"):
        s.margins(trace(12), trace(12), factors=(0,))


def test_budget_debits_unproductive_calls():
    groups = [{"misses": 3}, {"misses": 1}]
    slot = {"calls": 7, "audits": []}
    assert s.trial_class(slot) == "no_checkpoint"
    assert s.best_upto(groups, {"shape-000-refit": slot}, 3, 1)[1] == {
        "calls": 7,
        "fits": 1,
    }
    assert (
        s.trial_class({"audits": [{"violations": ["prior"], "gains": {"focal": 2}}]})
        == "would_break_protection"
    )
