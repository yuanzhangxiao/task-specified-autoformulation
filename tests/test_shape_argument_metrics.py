"""Decisions are averaged within equations before resampling entire blocks."""

from __future__ import annotations

import pytest

from scripts.shape_arguments import metrics, policies


def test_clustering_and_tie_rule():
    pairs = [(0, 0.1, 0.5), (0, 0.5, 0.1), (1, 0.3, 0.7), (1, 0.7, 0.3)]
    stats = metrics.pairing(pairs)
    assert stats["mean_difference"] == pytest.approx(0.0)
    assert stats["interval"] == pytest.approx([0, 0], abs=1e-15)
    assert stats["wins"] == stats["losses"] == 2 and not stats["ties"]
    assert metrics.outcome(0.0, 0.0001) == metrics.outcome(0.25, 0.26) == 0
    assert metrics.outcome(1, 0.2) == 1 and metrics.outcome(0.15, 1) == -1
    with pytest.raises(ValueError):
        metrics.outcome(1, float("nan"))


def test_shuffled_scores_and_missing_runs():
    methods = [*policies.POLICIES, "supplied", "known_operation", "starting"]
    values = {
        str(j): {
            "scores": {m: {"status": "ok", "nmse": j} for m in methods},
            "named": 0,
        }
        for j in range(3)
    }
    item = {
        "evaluation": {
            "law": {"group": "nested", "block": 1},
            "draws": values,
            "reference": {
                "screen": {
                    "rank": None,
                    "operation": "sin(T)",
                    "expected": "unavailable",
                    "table": [{"template": "A*X"}],
                }
            },
        }
    }
    assert len(metrics.score_rows(item, metrics.SHUFFLED)) == 9
    assert metrics.case_stats(item)["means"]["lm_fixed"] == 1
    values["1"]["scores"]["lm_fixed"] = {"status": "pole", "nmse": None}
    assert metrics.case_stats(item)["means"]["lm_fixed"] is None
    assert metrics.case_stats(item)["means"]["lm_shape"] == 1
