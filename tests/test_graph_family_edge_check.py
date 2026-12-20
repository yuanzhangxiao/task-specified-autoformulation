"""Report partial failures, compare original grids, reject unmatched schedules."""

from __future__ import annotations

import pytest

from scripts.graph_family import edge_check


def test_predictions_are_paired_and_incomplete_counts():
    obs = {
        "trajectory_id": "one",
        "time": [2, 3, 4, 5, 6],
        "inputs": {"a": [1] * 5},
        "targets": {"b": [1, 2, 3, 4, 5]},
        "auxiliaries": {},
        "covariates": {},
    }
    graph = {"input": "a", "target": "b", "scales": {"output": 2.0}}
    req = {"fold-1": {"one": edge_check.inputs(obs)}}
    models = {"fold-1": {"fixed": graph, "edges": graph}}
    row = {
        "fixed": {"gap": 0.0, "predicted": [1] * 5, "review": False},
        "edges": {"failure": "none"},
    }
    curves = {"fold-1": {"one": row}}
    result = edge_check.assess({"one": obs}, req, models, curves)
    assert result["fold"]["means"] == {"fixed": 1.875, "edges": None}
    row.pop("edges")
    with pytest.raises(ValueError, match="Mismatched"):
        edge_check.assess({"one": obs}, req, models, curves)
