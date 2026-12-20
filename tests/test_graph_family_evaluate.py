"""Omitted outcomes never change forecasts. Failures remain visible."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.graph_family import evaluate


def test_initial_reading_is_excluded_and_scale_is_frozen():
    scores = evaluate.one(
        {"predicted": [2, 1, 2], "gap": 0.0, "review": False}, np.array([2, 3, 4]), 2.0
    )
    assert scores["nmse"] == 1
    with pytest.raises(ValueError, match="Invalid"):
        evaluate.one({"predicted": [1, 1, 2]}, np.array([2, 1, 2]), 1)
    row = dict.fromkeys(evaluate.ORDER, scores)
    result = evaluate.summarize(
        {"a": row, "b": row | {"parent": {"failure": "timeout"}}}
    )
    assert result["parent"]["nmse"] is None and result["parent"]["failed"] == 1
    assert result["broad"]["nmse"] == 1 and not result["broad"]["review"]
    with pytest.raises(ValueError, match="paired"):
        evaluate.summarize({"a": {"broad": scores}})


def test_changed_schedules_cannot_be_paired():
    truth = {
        "time": [0, 1, 2, 3, 4],
        "trajectory_id": "a",
        "inputs": {"x": [1] * 5},
        "targets": {"u": [1, 2, 3, 4, 5]},
        "auxiliaries": {},
        "covariates": {},
    }
    r = evaluate.inputs(truth)
    graphs = {
        a: {"input": "x", "target": "u", "scales": {"output": 1.0}}
        for a in evaluate.ORDER
    }
    pred = {
        a: {"predicted": [1] * 5, "gap": 0.0, "review": False} for a in evaluate.ORDER
    }

    def test(parts):
        return evaluate.assess(
            dict.fromkeys(parts, graphs),
            {k: {"a": r} for k in parts},
            {k: {"a": pred} for k in parts},
            {"a": truth},
        )

    assert test(["fold-1", "group-1"])["fold"]["summary"]["broad"]["nmse"] == 7.5
    with pytest.raises(ValueError, match="duplicate"):
        test(["fold-1", "fold-2"])
    r["time"] = [0, 3, 6, 9, 12]
    with pytest.raises(ValueError, match="Unmatched"):
        test(["fold-1"])
