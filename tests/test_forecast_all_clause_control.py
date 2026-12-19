"""Check matched evidence and scoring boundaries for a single synthetic clause."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import clause_control, controls


def test_tied_design_has_one_observed_dataset_and_opposed_truths():
    prompts, rows = clause_control._pair("same")
    assert prompts["specified"].replace(clause_control.CLAUSE, "") == prompts["omitted"]
    assert all(r["inputs"]["u"] == r["inputs"]["v"] for r in rows)
    e = clause_control.schedules()
    a = [
        {
            "design": content_hash(x),
            "method": "test",
            "attempts": {
                "test": {"predicted": {"y": controls.mean(x, "u", 1.0).tolist()}}
            },
        }
        for x in e
    ]
    assert clause_control._loss(e, a, "u", "issued")["all"] == 0
    other = clause_control._loss(e, a, "v", "issued")
    assert other["equal"] == 0 < other["opposite"]
    with pytest.raises(ValueError, match="Different"):
        clause_control._loss(e, list(reversed(a)), "u", "issued")


def test_missing_prompts_cannot_drop_out_of_a_comparison(tmp_path):
    events = clause_control.schedules()
    pairs = {"same": clause_control._pair("same")}
    sealed_write(
        tmp_path / "locked.json",
        {
            "plan": "id",
            "predictions": {"same/omitted": "only"},
            "requests": content_hash(events),
        },
    )
    with pytest.raises(ValueError, match="Incomplete comparison"):
        clause_control.review(tmp_path, "id", pairs, events)
