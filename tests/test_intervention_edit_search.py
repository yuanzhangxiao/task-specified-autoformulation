"""Fitting-budget allocation, matched-rate controls and unchanged promotion rules."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import run_intervention_edit_search as run


def test_space_filling_schedule_uses_log_rates_and_ties_by_original_visit():
    pairs = [[-1, 1], [-1, 4], [-4, 1], [-4, 4]]
    assert run.spread_rates(pairs, pairs[0], 3) == [pairs[0], pairs[3], pairs[1]]
    assert run.spread_rates([[-1, 1], [-1, 4]], [-1, 4], 2) == [[-1, 4], [-1, 1]]


@pytest.mark.parametrize(
    "pairs,anchor,count",
    [
        ([[-1, 1], [-1, 1]], [-1, 1], 1),
        ([[1, 1]], [1, 1], 1),
        ([[-1, 1]], [-9, 1], 1),
        ([[-1, 1]], [-1, 1], 2),
    ],
)
def test_schedule_rejects_invalid_rate_design(pairs, anchor, count):
    with pytest.raises(ValueError):
        run.spread_rates(pairs, anchor, count)


def candidate(index, route, *, eligible=True, previous=False):
    return {
        "rank": index,
        "term": {"inputs": ["u", "u"], "centers": [1, 1]},
        "route": route,
        "eligible": eligible,
        "previously_tested": previous,
    }


def test_no_repeat_no_padding_and_equal_budget_across_distinct_supported_edits():
    rows = [
        candidate(1, "direct", previous=True),
        candidate(2, "memory"),
        candidate(3, "memory"),
        candidate(4, "increment"),
        candidate(None, "x", eligible=False),
    ]
    visits = [[-1, i + 1] for i in range(36)]
    edits, pairs = run.allocate({"candidates": rows}, visits, visits[5])
    assert [e["rank"] for e in edits] == [2, 4]
    assert len(pairs) == len({tuple(p) for p in pairs}) == 18
    assert pairs[0] == visits[5] and len(edits) * len(pairs) == run.BUDGET
    assert run.allocate({"candidates": [rows[0], rows[-1]]}, visits, visits[5]) == (
        [],
        [],
    )


def test_archived_rate_receipt_must_match_arm_and_its_roster(tmp_path):
    pair = [-2, 1]
    roster = {"artifact_sha256": "previous-plan"}
    key = run.paths.digest(pair)
    sealed_write(
        tmp_path / "fits/control" / f"{key}.json",
        {
            "upstream": run.paths.digest(["other-plan", "control", pair]),
            "result": {"status": "unresolved"},
        },
    )
    with pytest.raises(ValueError, match="Wrong archived matched fit"):
        run.archived_fit(tmp_path, roster, "control", pair)


def test_panel_selection_keeps_parent_when_lower_error_loses_shape():
    def row(kind, cost, mean, range_pass):
        def panel(event, passed):
            return {
                "mean_nmse": mean,
                "events": {event: {"features": {"excursion": passed}, "nmse": mean}},
            }

        return {
            "start": "incumbent",
            "kind": kind,
            "cost": cost,
            "turns_reproduced": True,
            "fitting": panel("train_0", True),
            "selection": panel("train_1", range_pass),
        }

    rows = {
        "parent": row("retain", 0, 0.05, True),
        "revision": row("lag", 6, 0.001, False),
    }
    result = run.choose(rows, {"revision"})
    assert result["selected"] == "parent"
    assert result["eligible_revisions"] == []
    assert result["diagnostics"]["revision"]["lost"] == [["train_1", "excursion"]]
