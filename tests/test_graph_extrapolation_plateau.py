"""Physical time, constant segments and whole-event eligibility."""

import numpy as np
import pytest

from scripts.graph_extrapolation import plateau as ph
from scripts.orion_feedback.data import Event


def evidence(u, y):
    return Event(np.arange(len(u), dtype=float) ** 2, np.asarray(u), np.asarray(y))


def candidate(loss):
    return {
        "optimizer": {
            "selection": {
                "nmse": loss,
                "command_change": 0.0,
                "plateau_penalty": 0.0,
                "risk": loss,
            }
        }
    }


def test_segments_interpolated_only():
    wave = evidence([0, 1, 1, 1, 1, 1, 0], [0, 0, 1, 0, 1, 0, 1])
    x = ph.qualify([wave])
    assert x["trigger"] and not x["previously_triggered"]
    assert x["segments"] == [
        [{"begin": 1.0, "end": 25.0, "turns": 3, "whole": False, "drive": 1.0}]
    ]
    whole = evidence([0] * 5, [0, 1, 0, 1, 0])
    assert ph.qualify([whole])["previously_triggered"]
    assert not ph.qualify([wave, whole])["trigger"]


@pytest.mark.parametrize(
    "u,y",
    [
        ([0, 0, 0, 1, 1, 1, 0], [0, 1, 0, 1, 0, 1, 0]),
        ([0, 1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0]),
        ([1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]),
        ([1, 0, 0, 0, 0, 0, 0], [0, 0, 0.1, 0, 0.1, 0, 0.1]),
        ([1, 0, 0, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5, 6]),
    ],
)
def test_inadequate_evidence(u, y):
    assert not ph.qualify([evidence(u, y)])["trigger"]


def test_require_alignment():
    for t in [[], [0, 0, 1], [0, 1], [0, np.nan, 2], [0, 2, 1]]:
        with pytest.raises(ValueError):
            ph.segments(t, [1, 2, 3], [1, 2, 3])


def test_selection():
    assert not ph.gate({"decision": {"oscillator": "outside_contract"}})
    assert ph.gate(
        {
            "decision": {
                "oscillator": "Need sustained oscillation evidence at constant command"
            }
        }
    )
    with pytest.raises(ValueError, match="Incomplete"):
        ph.choose({"cycle": candidate(1)})
    bad = {"failure": "infeasible"}
    for a, b, k in [
        (bad, bad, None),
        (candidate(1), bad, "oscillator"),
        (bad, candidate(0.5), "cycle"),
        (candidate(0.2), candidate(0.2), "oscillator"),
        (candidate(0.5), candidate(0.2), "cycle"),
    ]:
        assert ph.choose({"cycle": b, "oscillator": a}) == k
