"""Blocked folds cannot depend on outcomes or labels."""

from copy import deepcopy

import pytest

from scripts.orion_selection import blocks


def test_group_opposites_but_no_outcome_use():
    series = [0, 0, -1, 1, 0.5, 1.2, -2, 3, 1]
    rows = [{"time": [0.0, 0.1, 1.0], "inputs": {"x": [0.0, a, a / 2]}} for a in series]
    parts = blocks.blocks(rows)
    assert len(parts) == 3
    assert sorted(i for group in parts for i in group) == list(range(len(rows)))
    assert any({2, 3, 8} <= set(g) for g in parts)
    assert any({0, 1} <= set(g) for g in parts)
    z = deepcopy(rows[::-1])
    for r in z:
        r["inputs"] = {"q": [-5 * x for x in r["inputs"]["x"]]}
        r["time"] = [123 + 7 * t for t in r["time"]]
        r["targets"] = {"y": [4.0, 2.0, 11.0]}
    assert [sorted(len(rows) - 1 - i for i in g) for g in parts] == [
        sorted(g) for g in blocks.blocks(z)
    ]
    with pytest.raises(ValueError, match="three distinct"):
        blocks.blocks(rows[:4])
