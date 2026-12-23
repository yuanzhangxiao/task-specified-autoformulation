"""Verify the paper illustration, independent of private study artifacts."""

import pytest

pytest.importorskip("matplotlib")
from scripts.constructed_assessment import figure


def chart_example():
    return {
        "clock": [0, 0.25, 0.5, 0.75, 1],
        "pairs": [
            {
                "input": [0, 1, 1, 0, 0],
                "observed": [0, 0.12, 0.11, 0.19, 0.04],
                "c": [[0, 0.1, 0.1, 0, 0]],
                "h": [[0, 0, 0.1, 0.2, 0.1]],
            }
        ],
    }


def test_paper_figure_is_deterministic():
    summary = {
        "methods": {"graph": {"matrix": [[5, 0, 1], [2, 2, 0], [1, 1, 4]]}},
        "primary_contrasts": {
            "energy": {"interval": [0.04, 0.12], "reward_difference": 0.08},
            "broad": {"interval": [-0.03, 0.03], "reward_difference": 0.0},
        },
    }
    result = figure.render(chart_example(), summary)
    assert result["assessment.png"].startswith(b"\x89PNG")
    assert b"1/16" in result["assessment.svg"]
    assert result == figure.render(chart_example(), summary)


def test_reject_sustained_input_as_returning_example():
    case = chart_example()
    case["pairs"][0]["input"][-2:] = [1, 1]
    with pytest.raises(ValueError, match="returning"):
        figure.render(case, {})
