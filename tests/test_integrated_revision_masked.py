"""Distinguish a missing input from a present connection with a closed gate."""

import pytest

from scripts.information_revision import masked
from scripts.information_revision.evidence import Evidence, Uncertainty
from tests.test_integrated_revision_evidence import TARGETS, pair

ZERO = [0.0] * 4
UNIT = [1.0] * 4
PULSE = [0.0, 1.0, 0.0, 0.0]


def response(gate, connections, *, force=UNIT, addition=None):
    t = pair((ZERO, gate), (force, gate), TARGETS)
    point = {
        "model": {
            "hidden": ["zero"],
            "flows": [
                {"factors": xs, "effects": ["+" + q], "shape": kind}
                for q, kind, *xs in connections
            ],
        },
        "addition": addition,
    }
    return masked.study(Evidence(t), point)


def test_zero_on_both_segments_or_ramp_and_shape_of_first_factor():
    raw = [("y1", "level", "u1", "u2")]
    masked_out = response(ZERO, raw)
    assert masked_out["plain"] == 0 and masked_out["floor"] > 0
    assert masked_out["pairs"][0]["first"] == 2
    # One nonzero endpoint permits transmission anywhere in the segment.
    assert not response([0.0, 0.0, 1.0, 0.0], raw)["pairs"]
    assert not response(ZERO, [("y1", "inhibit", "u2", "u1")])["pairs"]
    assert response(ZERO, [("y1", "tanh", "u2", "u1")])["pairs"]
    assert not response(ZERO, raw, addition={"target": "y1", "axes": [{"name": "u1"}]})[
        "pairs"
    ]


def test_preserve_memory_after_an_input_disappears_and_new_path_opens():
    path = [("y1", "level", "z1", "u2"), ("z1", "level", "u1")]
    result = response([0.0, 0.0, 0.0, 1.0], path, force=PULSE)
    assert result["pairs"][0]["last"] == 2 and result["pairs"][0]["count"] == 1
    # Moving the gate upstream permanently blocks the pulse which ended earlier.
    other = [("y1", "level", "z1"), ("z1", "level", "u1", "u2")]
    result2 = response([0.0, 0.0, 0.0, 1.0], other, force=PULSE)
    assert result2["pairs"][0]["last"] == 3 and result2["floor"] > result["floor"]
    assert not response(UNIT, path, force=PULSE)["pairs"]


def test_clock_starts_errors_and_transitivity():
    a = pair((ZERO, ZERO), (UNIT, ZERO), TARGETS)
    ev = Evidence(a, Uncertainty("bounded", {"y1": 0.002}))
    with pytest.raises(ValueError, match="Clean"):
        masked.study(ev, None)
    assert masked.study(Evidence(a), None)["status"] == "outside_ode_scope"
    groups = {}
    for i, j in ((0, 1), (2, 3), (1, 3), (0, 2)):
        masked._merge(groups, i, j)
    assert groups[0] is groups[3]
    rows = [{"time": [0, 1], "targets": {"x": [0, k]}} for k in range(4)]
    assert masked.floor(rows, "x", 1, 1, {1: groups}) == {
        "floor": 1.25,
        "half_gap_sd": 1.5,
    }
