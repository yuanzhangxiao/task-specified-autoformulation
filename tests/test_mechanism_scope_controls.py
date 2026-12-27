"""The binary comparison measures obligation, preserving all common questions."""

import pytest

from scripts.mechanism_scope import controls


def test_prohibitions_are_not_positive_obligations():
    def case(i, kind, answer, read):
        return {
            "id": i,
            "probe": {"source": "u1", "target": "y1", "kind": kind},
            "reference": answer,
            "read": read,
        }

    cases = [
        case("a", "upstream", "forbidden", "forbidden"),
        case("b", "opposition", "required", "unclear"),
        case("c", "exclusive_relay", "required", "required"),
        case("d", "adaptation", "permitted", "required"),
    ]
    old = {k: {"original": "required", "omission": "allowed"} for k in ("a", "b", "d")}
    record = controls.comparable(cases, old)
    assert record["n"] == 3 and record["positives"] == 1
    assert record["results"]["original"]["overreach"] == 2
    assert record["results"]["omission"]["omission"] == 1
    assert (
        record["results"]["original"]["lost"]
        == record["results"]["original"]["corrected"]
        == 1
    )
    assert record["results"]["scoped"]["unclear"] == 1
    with pytest.raises(ValueError, match="eligible"):
        controls.comparable(cases, old | {"c": old["a"]})
    with pytest.raises(ValueError, match="verdict"):
        controls.comparable(cases, old | {"a": {}})


def test_charge_calls_by_receipt():
    r = {
        "panel": "contrast",
        "ballots": [{"request": "x"}],
        "votes": ["unstated"],
        "status": "unstated",
    }
    rx = {"seconds": 0.7, "tokens": 124}
    counted = controls.activity([r, r], {"x": rx})["contrast"]
    assert (counted["calls"], counted["tokens"], counted["n"]) == (1, 124, 2)
    with pytest.raises(ValueError, match="Unlinked"):
        controls.activity([r], {"x": rx, "y": rx})
