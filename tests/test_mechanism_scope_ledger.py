"""Avoid double-counting anonymous models in a comparison of two readers."""

import pytest

from scripts.mechanism_scope import ledger


def test_reader_denominators_and_optional_supplement():
    row = {
        "strict": False,
        "previous": False,
        "challenge": False,
        "initial": True,
        "current": True,
        "roles": ["combined"],
        "fit": 2.0,
        "slot": "u",
    }
    first = {"x": row}
    second = {"x": row | {"current": False}, "a": row | {"initial": False, "slot": "v"}}
    d = ledger.reviewed(first, second)
    assert d["x"]["paired"] and not d["x"]["direct"]
    assert d["a"]["paired"] is None
    with pytest.raises(ValueError, match="panels"):
        ledger.reviewed(first, {"a": row})
    with pytest.raises(ValueError, match="grades"):
        ledger.reviewed(first, {"x": row | {"fit": 1.0}})
