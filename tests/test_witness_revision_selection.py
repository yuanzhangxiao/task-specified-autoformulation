import pytest

from autoformalism.research.witness_selection import select
from scripts import run_t2_witness_revision as campaign


def scores(witness=1.0, curve=0.5, passed=True, added=0):
    return {
        "witness_loss": witness,
        "curve_loss": curve,
        "protected": {"event1/timing": passed, "event2/recovery": True},
        "added_parameters": added,
    }


def test_select_protects_each_passing_event_and_checks_real_improvement():
    entries = {
        "old": scores(),
        "equal": scores(),
        "bad": scores(0.1, passed=False),
        "worse": scores(0, 0.8),
        "first": scores(0.6),
        "better": scores(0.1, 0.4, added=1),
    }
    d = select(entries, entries, incumbent="old")
    assert d["eligible"] == ["old", "first", "better"]
    assert d["chosen"] == "better"
    assert "event1/timing" in d["reasons"]["bad"]
    assert select(entries, ["equal"], incumbent="old")["chosen"] == "old"


def test_no_measurable_witness_and_invalid_guards():
    a = scores(witness=None)
    d = select({"old": a, "alt": a | {"curve_loss": 0.2}}, ["alt"], incumbent="old")
    assert d["chosen"] == "old"
    for b in (scores(), a | {"protected": {}}, a | {"curve_loss": float("nan")}):
        with pytest.raises(ValueError):
            select({"old": a, "alt": b}, ["alt"], incumbent="old")


def test_campaign_rejects_invalid_budget_before_loading_rows(tmp_path):
    with pytest.raises(ValueError):
        campaign.run(tmp_path, budget=1)
