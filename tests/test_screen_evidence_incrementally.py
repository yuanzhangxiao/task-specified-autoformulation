"""A subset can certify contradiction. Exhaustion reproduces the reference decision."""

from fractions import Fraction
from itertools import permutations, product
from math import exp

import pytest

from scripts import evidence_decision_panels as reference
from scripts import screen_evidence_incrementally as screen


def interval(i: int, head: float, rate: float) -> dict:
    return {
        "event": f"train_{i}",
        "times": [0.0, 1.0],
        "heads": [head, head * exp(-rate)],
        "area_over_dt": 1.0,
    }


def test_short_intersection_is_valid_for_every_order_and_replays_full_range():
    intervals = [
        interval(0, 1.0, 0.03),
        interval(1, 2.0, 0.07),
        interval(2, 2.0, 0.03),
        interval(3, 0.0, 0.0),
    ]
    for tolerance, power in product((0.0001, 0.08), (1.0, 1.5)):
        full = reference.dry_check(intervals, power, tolerance)
        for order in permutations(intervals):
            got = screen.basin_screen(list(order), power, tolerance)
            assert got["status"] == full["status"]
            if full["status"] == "inconclusive":
                assert (got["k_min"], got["k_max"]) == (full["k_min"], full["k_max"])
            else:
                witness = [got["lower_witness"], got["upper_witness"]]
                assert (
                    reference.dry_check(witness, power, tolerance)["status"]
                    == full["status"]
                )


def test_bounded_probe_keeps_missing_evidence_unresolved():
    intervals = [
        interval(i, head, rate)
        for i, (head, rate) in enumerate(
            [(0.5, 0.01), (1.0, 0.01), (2.0, 0.1), (3.0, 0.2), (4.0, 0.12)]
        )
    ]
    order = screen.head_order(intervals)
    assert [r["heads"][0] for r in order] == [4.0, 0.5, 3.0, 1.0, 2.0]
    assert screen.basin_screen(order, 1.5, 0.0001, limit=1)["status"] == "pending"
    assert (
        screen.basin_screen(order, 1.5, 0.0001, limit=2)["status"] == "certified_reject"
    )
    assert screen.basin_screen([], 1.5, 0.0001, limit=0)["status"] == "inconclusive"
    with pytest.raises(ValueError, match="limit"):
        screen.basin_screen([], 1.5, 0.0001, limit=-1)


def test_responses_only_needed_when_arguments_repeat():
    signatures = [
        (name, (i, 0)) for i, name in enumerate(["single", "a", "b", "a", "a", "b"])
    ]
    reads = []

    def response(point):
        reads.append(point[0])
        assert point != (0, 0)
        return Fraction(1 if point[0] == 5 else 0)

    # Strict > tolerance. A spread of one has minimax error exactly one half.
    out = screen.equality_screen(signatures, response, 0.5)
    assert out["status"] == "inconclusive"
    assert sorted(reads) == [1, 2, 3, 4, 5]
    reads.clear()
    got = screen.equality_screen(signatures, response, 0.25)
    assert got["status"] == "certified_reject" and got["witness"] == [[2, 0], [5, 0]]
    assert got["response_reads"] == len(reads)
    assert screen.equality_screen(signatures, response, 0.25, limit=3) == {
        "status": "pending",
        "response_reads": 0,
        "keys_examined": 3,
    }


def test_all_small_groups_agree_with_range_test_even_on_early_stop():
    signs = [("a", (0, 0)), ("b", (1, 0)), ("a", (2, 0)), ("b", (3, 0))]
    for vals in product(range(3), repeat=4):
        out = screen.equality_screen(
            signs, lambda i, vals=vals: Fraction(vals[i[0]]), 0.5
        )
        assert (out["status"] == "certified_reject") == (
            abs(vals[0] - vals[2]) > 1 or abs(vals[1] - vals[3]) > 1
        )
    with pytest.raises(ValueError, match="tolerance"):
        screen.equality_screen([], lambda _: Fraction(), -1)
