"""New command design depends only on ranges, clock and initial observations."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from scripts.graph_family import schedules


def observations():
    t = np.linspace(1, 5, 41)
    return [
        {
            "trajectory_id": str(i),
            "time": t.tolist(),
            "inputs": {"c": np.linspace(0, i, 41).tolist()},
            "targets": {"m": (i * (1 + t)).tolist()},
            "auxiliaries": {},
            "covariates": {},
        }
        for i in (-1, 1)
    ]


def test_deterministic_and_independent_of_waveform():
    events = observations()
    first = schedules.design(events)
    copies = deepcopy(events)
    for row in copies:
        row["targets"]["m"][1:] = [1.0] * 40
    assert first == schedules.design(copies[::-1])
    assert len(first) == 32
    for i, v in enumerate(first):
        req = v["request"]
        assert "targets" not in req and req["initial"] == {"m": 0.0}
        u = np.array(req["inputs"]["c"])
        assert abs(u).max() <= 0.95 and u[0] == 0.0
        assert np.sign(u[np.flatnonzero(u)[0]]) == (-1) ** i


def test_no_signed_range_and_invalid_clock():
    rows = observations()
    with pytest.raises(ValueError):
        schedules.design(rows[:1])
    rows[1]["time"][-1] += 1.0
    with pytest.raises(ValueError):
        schedules.design(rows)
