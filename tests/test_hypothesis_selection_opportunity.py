"""Verify deletion certificates and the distinction between conflict and ignorance."""

from itertools import product

import pytest

from scripts.hypothesis_selection import opportunity


def test_all_three_slot_four_requirement_tables():
    slots = ["a", "b", "c"]
    for masks in product(range(8), repeat=4):
        result = opportunity.inspect(list(masks), slots)
        rows = [
            {i for i, mask in enumerate(masks) if mask & (1 << j)} for j in range(3)
        ]
        assert result["count"] == sum(len(s) == 4 for s in rows)
        if not result["count"]:
            indices = set(result["blocking"])
            assert indices and not any(indices <= s for s in rows)
            assert (len(indices) == 1) == (0 in masks)
            for i in indices:
                witness = slots.index(result["witnesses"][str(i)])
                assert indices - {i} <= rows[witness]


def test_an_unresolved_mechanism_is_not_a_conflict():
    claims = [{"kind": "return_loop", "source": "y1", "target": "y1"}]
    h = {
        "list": {"a": {"review": {"findings": [claims[0] | {"status": "unresolved"}]}}},
        "sets": {"F": {"supported": []}},
        "selection": {"original": {"F": {"scope": ["a"]}}},
    }
    result = opportunity.explain(h, claims, "F")
    assert result["compatible"]["count"] == 1
    assert result["verified"]["count"] == 0 and result["verified"]["blocking"] == [0]
    with pytest.raises(ValueError, match="evidence order"):
        opportunity.explain(h, [claims[0] | {"kind": "negative_loop"}], "F")
    assert opportunity.inspect([], ["a"])["status"] == "no_claims"
    assert opportunity.inspect([0], [])["status"] == "no_fits"
    with pytest.raises(ValueError):
        opportunity.inspect([2], ["a"])
