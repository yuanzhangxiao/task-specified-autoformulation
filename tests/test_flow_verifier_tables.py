"""Selection advice and mandatory endorsements have different denominators."""

import pytest

from scripts.flow_verifier import tables
from scripts.hypothesis_selection.policy import Candidate
from scripts.independent_verifier import selection


def option(key, loss, cost, status):
    finding = {
        "kind": "path",
        "source": "u1",
        "target": "y1",
        "role": "required",
        "veto": False,
        "status": status,
    }
    return Candidate(key, loss, (cost,), key, (finding,), ())


def row(*candidates, covered=True):
    r = selection.recommend(list(candidates), covered)
    return tables.compare({"selection": {"complete": r}})


def test_same_feasibility_different_bands_can_change_winner():
    a = option("a", 1.0, 1, "unresolved")
    b = option("b", 1.04, 3, "consistent")
    c = option("c", 1.08, 1, "consistent")
    first = row(a, b, c)
    assert first["forecast"] == first["endorsement"] == "b"
    assert first["lead"] == "c" and first["lead_grade"] == "supported"
    assert first["lead_minus_forecast"] == pytest.approx(0.04)
    assert first == row(c, b, a)


def test_provisional_lead_is_never_a_whole_endorsement():
    a = option("a", 0.01, 1, "conflict")
    b = option("b", 0.13, 4, "unresolved")
    c = row(a, b)
    assert c["forecast"] == "a" and c["lead"] == "b"
    assert c["lead_grade"] == "provisional" and not c["endorsement"]
    assert row(a)["lead_grade"] == "all_conflict"
    assert row(b, covered=False)["lead_grade"] == "interpretation_gap"
    assert row(option("c", 0.01, 1, "consistent"), covered=False)["lead"] is None
    assert row(b)["lead"] == row(b)["forecast"] and not row(b)["forecast_endorsed"]
