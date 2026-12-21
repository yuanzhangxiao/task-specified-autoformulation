"""Hold the prefix and budget fixed when expansion happens later."""

import pytest

from scripts.curve_families import fit, positive, search
from scripts.shape_screen import delayed

pytest.importorskip("casadi")


def test_cannot_charge_under_or_over_budget():
    with pytest.raises(ValueError, match="budget"):
        delayed.State({}, {}).summary()
    with pytest.raises(ValueError, match="budget"):
        delayed.State({}, {}, history=({"solves": 3},) * search.ROUNDS).summary()


def test_delayed_replays_prefix_before_expansion(tmp_path):
    box = positive.make("product")
    initial = fit.reference(box["case"])
    out = delayed.compare(tmp_path, "decision", box, initial)
    starter = out["starter"]
    for j, item in enumerate(out["opening"]):
        assert item["history"][:j] == starter["history"][:j]
        assert all(t["arm"] == "three_shapes" for t in item["history"][j:])
        assert item["solves"] <= 2 * search.ROUNDS
        assert item["nmse"] <= initial["scores"]["nmse"]
    assert delayed.compare(tmp_path, "decision", box, initial) == out
    with pytest.raises(ValueError, match="Checkpoint plan"):
        delayed.compare(tmp_path, "changed", box, initial)
