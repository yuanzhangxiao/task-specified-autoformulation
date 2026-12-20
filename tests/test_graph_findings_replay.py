"""Blind independent ODE replays on artificial inputs."""

import numpy as np
import pytest

from scripts.graph_findings import replay
from tests.test_closed_response_dynamics import law


def test_all_corners_and_shared_constant():
    t = np.array([0.1, 2.2, 2.201, 2.205, 4.1, 8.3])
    u = np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
    y = replay.piecewise(t, u, [0.5], lambda y, w: w)
    assert y[-1, 0] == pytest.approx(0.505, abs=1.0e-10)
    with pytest.raises(ValueError):
        replay.piecewise(t[::-1], u, [0.5], lambda y, w: w)


def test_request_simulation_and_validation():
    g, p, e = law()
    data = {
        "graph": g,
        "coefficients": {
            k: float(v) for (k, *_), v in zip(replay.dyn.names(g), p, strict=True)
        },
    }
    direct = replay.pulse(data, e)
    fast = replay.dyn.simulate(data, [e])[0]
    sd = {"p": 1.0, "q": 1.0}
    diff = replay.difference(fast, direct, sd)
    assert max(diff.values()) < 2.0e-5
    with pytest.raises(ValueError):
        replay.difference(fast, direct, {"p": 1.0})
    with pytest.raises(ValueError):
        replay.difference(fast, direct, {"p": 0.0, "q": 1.0})
