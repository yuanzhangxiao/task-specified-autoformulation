"""The primary influence question requires holding coefficients fixed."""

import pytest

from scripts.mechanism_scope import paired


def test_pairs_count_equations_once_and_report_lost_support():
    old = {"x": "af", "y": "bf"}
    new = {"x": "af", "z": "cf"}
    rows = {
        k: {"previous": {"supported": k == "x"}, "current": {"supported": k == "y"}}
        for k in "xyz"
    }
    selected = {
        "previous_revision/primary": {"key": "x", "supported": True},
        "previous_control/primary": {"key": "x", "supported": True},
        "combined/primary": {"key": "z", "supported": False},
    }
    response = paired.assignment(rows, old, new, selected)
    assert len(response) == 3
    assert response["bf"]["challenge"] and not response["cf"]["initial"]
    assert not response["af"]["challenge"] and len(response["af"]["roles"]) == 2
    assert paired.transition(rows) == {
        "n": 3,
        "gained": 1,
        "lost": 1,
        "both": 0,
        "neither": 1,
    }
    with pytest.raises(ValueError, match="Changed"):
        paired.assignment(rows, old, new | {"x": "a9"}, selected)
    with pytest.raises(ValueError, match="Incomplete"):
        paired.assignment(rows, old, {"x": "af"}, selected)
    selected["combined/primary"]["supported"] = True
    with pytest.raises(ValueError, match="Assessment"):
        paired.assignment(rows, old, new, selected)
