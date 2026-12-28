"""Distinguish a supported invitation from a supported forecast."""

import pytest

from scripts.verification_feedback.isolated import isolated
from tests.test_verification_feedback_choices import row, trial


def test_only_the_separately_bound_parent_can_compete_in_the_replay():
    parent = row(0.1, "conflict")
    records = {"new-00-0": trial(0.103)}
    full = isolated(parent, records, True)
    assert full["choice"] == "new-00-0"
    assert full["endorsed"] and full["newly_passed"] == 1
    partial = isolated(parent, records, False)
    assert partial["choice"] == "input"
    assert partial["pass_in_band"] and not partial["endorsed"]
    assert partial["selected_grade"] == "conflicting"


def test_supported_alternative_is_measured_against_recomputed_loss_floor():
    records = {"a": trial(0.099), "b": trial(0.05, "unresolved")}
    r = isolated(row(0.1, "conflict"), records, True)
    assert r["choice"] == "b"
    assert r["any_pass"] and not r["pass_in_band"]
    assert not r["endorsed"] and r["conflict_to_unresolved"] == 1
    assert r["pass_loss"] < r["parent_loss"]


def test_protection_replay_never_records_a_rejected_fit_as_its_selection():
    parent = row(0.1, "unresolved")
    result = isolated(parent, {"c": trial(0.001, "conflict", False)}, False)
    assert result["choice"] == "input" and result["unfiltered_choice"] == "c"
    assert result["unfiltered_conflicts_added"] == 1
    assert not result["any_pass"]
    assert result["protected"] == 0
    with pytest.raises(ValueError, match="lost a prior"):
        isolated(parent, {"c": trial(0.001, "conflict", True)}, False)


def test_missing_fits_leave_the_unresolved_diagnosis_in_place():
    p = row(0.05, "unresolved")
    r = isolated(p, {"a": {"assessment": None}}, True)
    assert not r["any_pass"] and r["selected_grade"] == "unresolved"
    assert r == isolated(p, {}, True)
    with pytest.raises(ValueError, match="failed parent"):
        isolated(row(0.1, "consistent"), {}, True)
    with pytest.raises(ValueError, match="distinct"):
        isolated(p, {"input": trial(0.01)}, False)
