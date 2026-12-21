"""The CPU frontier must preserve the original deterministic choices."""

import numpy as np
import pytest

from scripts.equal_expansion import menus, timing


def test_independent_enumeration_prefix():
    slots = {x: {"text": x} for x in ("left", "right")}
    wide = menus.distinct(
        menus.candidates(slots, menus.search.families("wide", 0), "wide"), []
    )
    for clue in (
        {"status": "unavailable"},
        {"status": "estimated", "one_direction": 0.1, "direction": [1, -0.5]},
    ):
        entries = timing._stream(slots, clue, wide)
        prefix = [next(entries).record() for _ in range(192)]
        assert prefix == menus.portfolio(slots, clue, [], blocks=32)["deterministic"]


def test_timing_cannot_use_future_blocks(monkeypatch):
    monkeypatch.setattr(timing, "COUNT", 2)
    baseline = {"blocks": [{"training": 1.0}, {"training": 0.9}, {"training": 0.0001}]}
    curve = {
        "elapsed_ns": [500000000, 1200000000],
        "candidates": [{"training": 0.08}] * 8 + [{"training": 0.02}] * 8,
    }
    for grant, blocks, score in [
        (None, 2, 0.9),
        (0.49, 2, 0.9),
        (0.5, 10, 0.08),
        (1.19, 10, 0.08),
        (1.2, 18, 0.02),
        (3.0, 18, 0.02),
    ]:
        usage, row = timing.prices(baseline, curve, grant)
        assert usage["used"] <= (grant or 0.0)
        assert usage["blocks"] == blocks
        assert row["training"] == score
    with pytest.raises(ValueError):
        timing.prices(baseline, curve, np.inf)
    with pytest.raises(ValueError):
        timing.prices(baseline, curve | {"elapsed_ns": [2, 2]}, 1)
