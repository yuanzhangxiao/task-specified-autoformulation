"""Scoring should not inflate accuracy on abstentions or paired statements."""

import pytest

from scripts.mechanism_scope import wording


def sample():
    rows = []
    labels = {}
    for i, (truth, status) in enumerate(
        zip(
            ["required", "permitted", "unstated", "forbidden", "required", "forbidden"],
            ["required", "unstated", "forbidden", "unclear", "forbidden", "forbidden"],
            strict=True,
        )
    ):
        rows.append(
            {
                "panel": "blind",
                "identifier": str(i),
                "votes": [status] * 3,
                "status": status,
                "probe": {},
                "statement": "test",
                "aliases": {},
            }
        )
        labels[str(i)] = {"pair": str(i // 2), "reason": "key", "status": truth}
    return rows, labels


def test_denominators():
    rows, key = sample()
    s = wording.blind(rows, key)["results"]
    assert s["n"] == 6 and s["exact"] == 2 and s["role"] == 3
    assert s["pairs"] == 3 and s["paired_exact"] == 0 and s["paired_role"] == 1
    assert s["overreach"] == s["missed"] == s["reversed"] == 1
    with pytest.raises(ValueError, match="Mismatched"):
        wording.blind(rows[:-1], key)
    key["0"]["pair"] = "separate"
    with pytest.raises(ValueError, match="two"):
        wording.blind(rows, key)
    with pytest.raises(ValueError):
        wording.role("credible")
