"""All predictions stay in the ledger, including failed comparisons."""

from copy import deepcopy

import pytest

from scripts.graph_panel import score


def stage(offset=0.0):
    row = {"targets": {"a": [4.0, 2.0 + offset, 1.0]}}
    choices = {
        k: {"predicted": {"a": [4.0, v, 1.0]}, "warnings": [], "status": "forecast"}
        for k, v in [("direct", 0.0), ("response_reference", 4.0), ("midpoint", 2.0)]
    }
    rec = {
        "method": "direct",
        "previous": "response_reference",
        "attempts": choices,
        "fallback_after_failure": False,
        "unassessed_domains": [],
        "original_support": {"unvaried_in_training": []},
        "comparison": {"disagreement": 8.0, "memory_fraction": 1.0},
    }
    return row | {"trajectory_id": "train_0"}, rec, {"scales": {"a": 1.0}}


def test_numerical_comparison_cannot_omit_failed_events():
    row, forecast, decision = stage()
    outcome = score.event(row, forecast, decision)
    assert outcome["scores"]["primary"]["nmse"] == 2.0
    assert outcome["scores"]["midpoint"]["nmse"] == 0.0
    assert outcome["scores"]["support_blend"]["nmse"] is None
    stats = score.summary([outcome])
    assert stats["scores"]["support_blend"]["failed"] == 1
    assert stats["warning_audit"]["spread_vs_rmse"] is None
    assert score.summary([])["events"] == 0
    changed = deepcopy(forecast)
    changed["comparison"]["disagreement"] = 400.0
    with pytest.raises(ValueError, match="identity"):
        score.event(row, changed, decision)
    changed["attempts"]["direct"] = {"status": "failed", "reason": "integration"}
    with pytest.raises(ValueError, match="Missing"):
        score.event(row, changed, decision)


def test_warning_is_computed_before_future_values():
    a = score.event(*stage())
    b = score.event(*stage(77.0))
    assert a["diagnostic"] == b["diagnostic"]
    assert b["scores"]["primary"]["nmse"] > a["scores"]["primary"]["nmse"]
