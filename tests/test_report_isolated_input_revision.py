"""Check report routing, between-knot input activity and numerical replay."""

import pytest

from scripts import report_isolated_input_revision as report


@pytest.mark.parametrize("route,index", [("direct", 0), ("memory", 1)])
def test_places_the_signed_edit_on_the_right_equation(monkeypatch, route, index):
    monkeypatch.setattr(report, "equation", lambda model: "dy/dt = f\ndz/dt = g")
    model = {
        "added_input_product": {
            "route": route,
            "coefficient": -0.125,
            "inputs": ["feed", "feed"],
            "centers": [3, 3],
        }
    }
    lines = report.edited_equation(model).splitlines()
    assert lines[index].endswith(" - 0.125 (feed - 3)²")
    assert "(feed" not in lines[1 - index]


def test_reconstructs_active_input_products_and_checks_saved_scores():
    old = {"inputs": ["a", "a"], "centers": [1, 1]}
    new = {"inputs": ["b", "c"], "centers": [0, 0]}
    row = {"supplied": {"a": [1, 1], "b": [0, 1], "c": [1, 0]}}
    assert report.input_changes(row, old, new)
    assert not report.input_changes(row, new, old)
    report._check_score(0.4, 0.4)
    with pytest.raises(ValueError, match="Forecast NMSE"):
        report._check_score(0.4, 0.3)


def test_only_informative_matching_gain_evidence_is_displayed():
    roster = {
        "artifact_sha256": "ab",
        "fitting_events": ["e0", "e1"],
        "nomination": {"selected": {"inputs": ["x", "x"]}},
    }
    gain = {
        "roster": "ab",
        "term": {"inputs": ["x", "x"]},
        "nominated_gain": 0.14,
        "nonworsening_interval": [0, 0.28],
        "fitting_events": {
            "e0": {"best_single_gain": None},
            "e1": {
                "best_single_gain": 0.14,
                "mse_before": 0.8,
                "mse_at_nominated_gain": 0.7,
            },
        },
    }
    html = report.gain_section(gain, roster, "K")
    assert "e1" in html and "e0" not in html and "[0, 0.28]" in html
    with pytest.raises(ValueError, match="different fitting evidence"):
        report.gain_section(gain | {"roster": "different"}, roster, "K")
