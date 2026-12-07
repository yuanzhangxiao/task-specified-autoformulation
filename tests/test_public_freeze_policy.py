"""Witness soundness, positivity, incomplete forecasts and complexity decisions."""

import numpy as np

from autoformalism.research.public_freeze_policy import (
    decide_primary,
    equality_screen,
    score_panel,
)


def test_equal_feedback_subsystem_requires_matching_ancestor_initials_and_histories():
    model = {
        "rhs_sources": {"a": ["b"], "b": ["a", "u"]},
        "initial_dependencies": {"a": ["a"], "b": ["b"]},
        "target_kinds": {"a": "differential", "b": "differential"},
    }
    a = {
        "id": "train_000",
        "time": [0, 1, 2, 3],
        "targets": {"a": [0, 2, 9, 12], "b": [4, 3, 2, 1]},
        "supplied": {"u": [0, 0, 1, 1]},
    }
    b = {
        "id": "train_001",
        "time": [0, 1, 2, 3],
        "targets": {"a": [0, 4, -9, -12], "b": [4, 3, 2, 1]},
        "supplied": {"u": [0, 0, -1, -1]},
    }
    screen = equality_screen(model, [a, b], {"a": 1, "b": 1}, 0.1)
    assert len(screen["witnesses"]) == 1
    assert screen["witnesses"][0]["time"] == 1
    assert screen["witnesses"][0]["minimum_one_event_error"] == 1
    b["targets"]["b"][0] += 1
    assert not equality_screen(model, [a, b], {"a": 1, "b": 1}, 0.1)["excluded"]


def test_incomplete_event_or_negative_state_prevents_eligibility():
    row = {"id": "val_0", "time": list(range(8)), "targets": {"x": [1] * 8}}
    curves = {"val_0": {"x": [1] * 6 + [-0.3, 1]}}
    result = score_panel(curves, [row], {"x": 1}, {"x": "nonnegative"}, 1e-8)
    assert result["mean"] > 0
    assert result["hard_issues"][0][-1] == -0.3
    result = score_panel({}, [row], {"x": 1}, {}, 1e-8)
    assert result["mean"] is None
    assert result["by_target"]["x"] is None


def test_simpler_only_within_margin_among_fully_eligible_candidates():
    descriptions = {
        k: {"latent_states": [0] * h, "parameter_count": c}
        for k, h, c in [("reference", 0, 3), ("larger", 1, 4), ("absent", 0, 1)]
    }
    scores = {
        k: {"mean": m, "shape_failures": 0, "hard_issues": []}
        for k, m in [("reference", 0.021), ("larger", 0.012), ("absent", 0.002)]
    }
    eligible = ["reference", "larger"]
    assert decide_primary(scores, descriptions, eligible, 0.1, 0.01) == "reference"
    scores["reference"]["mean"] = 0.025
    assert decide_primary(scores, descriptions, eligible, 0.1, 0.01) == "larger"
    scores["larger"]["hard_issues"] = ["negative"]
    scores["reference"]["mean"] = None
    assert decide_primary(scores, descriptions, eligible, 0.1, 0.01) is None


def test_equivalent_histories_screen_agrees_with_direct_pairwise_calculation():
    desc = {
        "rhs_sources": {"y": ["u"]},
        "initial_dependencies": {"y": ["y"]},
        "target_kinds": {"y": "differential"},
    }
    for mask in range(8):
        records = []
        for i in range(3):
            u = [0, (mask >> i) & 1, i]
            records.append(
                {
                    "id": f"train_{i}",
                    "time": [0, 1, 2],
                    "supplied": {"u": u},
                    "targets": {"y": [0, i, 2 * i]},
                }
            )
        # Exhaustive oracle compares histories directly for all pairs and prefixes.
        unequal = any(
            a["supplied"]["u"][: i + 1] == b["supplied"]["u"][: i + 1]
            and np.abs(a["targets"]["y"][i] - b["targets"]["y"][i]) > 0.02
            for j, a in enumerate(records)
            for b in records[:j]
            for i in range(3)
        )
        assert equality_screen(desc, records, {"y": 1}, 0.01)["excluded"] == unequal
