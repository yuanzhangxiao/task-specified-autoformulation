"""In a small graph, witnesses must respect implication and nonimplication."""

import pytest

from scripts.mechanism_scope import graph_controls as checks


def test_implications_and_lack_of_converses():
    item = checks.exhaust(("absent", "+", "-"))
    assert item["states"] == 3 ** len(checks.EDGES)
    assert item["implications"] == len(item["converse_failures"])
    assert min(item["converse_failures"].values()) > 0


def test_declared_inactive_bypass_cannot_prove_exclusion():
    blank = ("absent",) * 4
    route = checks.verify(("absent", "+", "+", *blank))
    assert {"hidden_relay", "exclusive_relay"} <= route
    conditional = checks.verify(("inactive", "+", "+", *blank))
    assert "exclusive_relay" not in conditional
    with pytest.raises(ValueError):
        checks.verify(("unknown", "+", "+", *blank))
