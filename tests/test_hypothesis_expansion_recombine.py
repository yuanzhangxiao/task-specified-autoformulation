"""Pairing value conditional on an identical set of individual hypotheses."""

from itertools import permutations
from statistics import mean

import pytest

from scripts.hypothesis_expansion import recombine as r
from scripts.latent_predictions import signatures

A = signatures.signature("serial")
B = signatures.signature("single")


def row(seed, a=A, b=B, **changes):
    return {
        "mode": "direct",
        "role": "blind",
        "arm": "two",
        "seed": seed,
        "pair": {"A": a, "B": b},
        "prior": False,
    } | changes


def test_counts_when_only_the_assignment_changes():
    balanced = [row(1), row(2, B, A)]
    redundant = [row(1, A, A), row(2, B, B)]
    before, after = [
        r.compare(s)["complete"]["two"]["counts"]["distinct"]
        for s in (balanced, redundant)
    ]
    assert before == {"observed": 2, "random_mean": 1.0, "optimal": 2}
    assert after == before | {"observed": 0}


def test_exact_mean_and_maximum_by_enumeration():
    c = B | {"doubling": "more_than_twice"}
    group = [row(1), row(2, B, c), row(3, B, A), row(4, A, B), row(5, c, c)]
    envelope = r.feasible_predictions()
    assert len(envelope) == 16
    out = r.summarize(group, envelope)
    assert out["movable"] == out["pairs"] == 5
    values = [
        [
            sum(column)
            for column in zip(
                *[
                    r.marks(x["pair"]["A"], y["pair"]["B"], envelope)
                    for x, y in zip(group, other, strict=True)
                ],
                strict=True,
            )
        ]
        for other in permutations(group)
    ]
    for n, key in enumerate(r.METRICS):
        counts = [item[n] for item in values]
        assert out["counts"][key] == {
            "observed": counts[0],
            "random_mean": mean(counts),
            "optimal": max(counts),
        }


def test_recombination_never_conflates_roles_modes_or_invalid_arms():
    rows = [
        row(1, A, A),
        row(2, B, B, mode="primary"),
        row(3, B, B, role="labelled"),
        row(4, prior=True),
        row(1, arm="competing"),
        row(2, arm="competing", pair={}),
    ]
    result = r.compare(rows)
    assert result["complete"]["two"]["movable"] == 0
    assert result["complete"]["two"]["counts"]["distinct"]["optimal"] == 0
    assert (
        result["common"]["two"]["pairs"] == result["common"]["competing"]["pairs"] == 1
    )
    with pytest.raises(ValueError, match="repeated"):
        r.compare([row(1), row(1)])
    with pytest.raises(ValueError, match="complete"):
        r.compare_group([row(1), row(3, arm="independent")], {})
