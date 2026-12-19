"""Computational comparisons fail if measured work diverges from the prior study."""

import pytest

from scripts.graph_release import timing


def test_pair_reproduces_and_refuses_changed_counts():
    item = timing.locks.plain(timing.graph.small(0))
    result = timing._graphs(0, True, item)
    assert set(result) == {"brute", "packed"}
    item["brute"]["tested"] += 1
    with pytest.raises(ArithmeticError):
        timing._graphs(0, False, item)


def test_clock_totals_and_invalid_panels():
    def line(n):
        return {"a": {"cpu": n * 10**9, "wall": (n + 1) * 10**9}}

    d = timing.aggregate([[line(1), line(4)], [line(5), line(4)], [line(7), line(4)]])
    assert d["a"]["cpu"]["median"] == 9.0
    assert d["a"]["wall"]["seconds"] == [7.0, 11.0, 13.0]
    with pytest.raises(ValueError):
        timing.aggregate([[], [line(3)]])
