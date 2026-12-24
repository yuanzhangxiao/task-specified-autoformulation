"""Additional mathematical forms can make one reply usable or introduce ambiguity."""

import pytest

from scripts.hypothesis_expansion import breadth, competition, matched

ADDED = {"onset": "flat_tangent", "doubling": "less_than_twice", "after": "declining"}


def make():
    answer = {"A": ADDED, "B": matched.PRED["single"]}
    rows = []
    for arm in competition.CONDITIONS:
        for i in range(3):
            pair = answer if i != 1 else {"A": answer["A"]}
            rows.append(
                {
                    "prior": i == 2,
                    "role": "a",
                    "seed": i,
                    "arm": arm,
                    "mode": "base",
                    "pair": pair,
                    "status": "valid" if i != 1 else "incomplete",
                }
            )
    return rows


def test_loss_transfer_fixes_the_library_and_preserves_unavailable_cases():
    loss = {
        "profile": {"control": {}},
        "offers": [{"slot": 0, "checks": {"control": {"id": "extension"}}}],
    }
    doc = {"slots": [{"claim": ADDED}], "answers": None}
    results = breadth.study(doc, make(), loss)
    assert results["original"]["conditions"]["two"]["distinct"] == 0
    assert results["menu"]["conditions"]["two"]["distinct"] == 0
    n = results["menu_loss"]["conditions"]["two"]
    assert n["distinct"] == n["random"] == n["best"] == 1
    assert n["either"] == n["n"] == 2
    assert results["menu_loss"]["paired"]["two"]["ties"] == 2
    assert "qwen" not in results
    with pytest.raises(ValueError, match="Missing"):
        breadth.study(doc, [], loss)
    with pytest.raises(ValueError, match="Unmatched"):
        breadth.study(doc, make()[1:], loss)
    with pytest.raises(ValueError, match="Unmatched"):
        breadth.study(doc, make() + make(), loss)


def test_same_qualitative_law_cannot_have_two_different_predictions():
    doc = {
        "slots": [{"claim": ADDED}, {"claim": ADDED | {"doubling": "twice"}}],
        "answers": None,
    }
    loss = {
        "profile": {"control": {}},
        "offers": [
            {"slot": i, "checks": {"control": {"id": "extension"}}} for i in range(2)
        ],
    }
    with pytest.raises(ValueError, match="Inconsistent"):
        breadth.libraries(doc, loss)
