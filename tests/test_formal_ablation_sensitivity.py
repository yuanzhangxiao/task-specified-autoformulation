"""Check sensitivity bounds on fixed predictions with shared panel identities."""

import json

import pytest

from scripts.formal_ablations.sensitivity import extremes


def test_absolute_and_relative_extrema_can_omit_different_panels():
    # The first panel contributes more absolute improvement, but its
    # fractional gain is smaller. A single ordering cannot optimize both.
    panels = {"a": (100, 95), "b": (2, 1), "c": (1, 1)}
    result = extremes(panels, 1)
    assert result["subsets"] == result["strictly_lower"] == 3
    assert result["max_delta"] == -0.5
    assert result["min_delta"] == -3
    assert result["max_relative_delta"] == pytest.approx(-5 / 101)
    assert json.loads(result["removed_at_max_relative_delta"]) == ["b"]
    assert extremes(panels, 2)["equal"] == 1
    assert extremes(panels, 0)["min_delta"] == -2
    assert extremes(dict(reversed(panels.items())), 1) == result


def test_undefined_relative_omission_retains_absolute_score():
    result = extremes({"a": (0, 1), "b": (1, 0)}, 1)
    assert result["strictly_lower"] == result["strictly_higher"] == 1
    assert result["relative_defined"] == 1
    assert result["max_relative_delta"] is result["min_relative_delta"] is None


def test_bad_input_does_not_drop_panels():
    with pytest.raises(ValueError, match="panel loss"):
        extremes({"p": (float("nan"), 1)}, 0)
    with pytest.raises(ValueError, match="Omission count"):
        extremes({"p": (0.0, 0.0)}, 1)
