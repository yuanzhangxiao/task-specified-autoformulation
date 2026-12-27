"""Paired counterfactual tests on a system with an analytic step response."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths import graph, integrate
from scripts.flow_verifier import clamp
from scripts.independent_verifier import measurement, training
from tests.test_feedback_paths_campaign import brief


def panel(sign=1):
    events = []
    time = np.arange(61)
    for i in range(2):
        supply = sign * np.minimum(time, 1) * (i == 0)
        events.append(
            {
                "trajectory_id": f"train_{i}",
                "time": time.tolist(),
                "inputs": {"drive": supply.tolist()},
                "auxiliaries": {"load": np.ones(61).tolist()},
                "targets": {"position": (np.abs(supply)).tolist()},
                "covariates": {},
            }
        )
    return training.Training.prepare(brief(), events)


def system(t):
    def term(effect, source):
        return graph.Flow((effect,), "level", (source,))

    f = integrate.Field.build(
        t.brief,
        graph.Model(
            ("zero",),
            (
                term("+y1", "u1"),
                term("-y1", "y1"),
                term("-y1", "z1"),
                term("+z1", "u1"),
                term("-z1", "z1"),
            ),
        ),
    )
    pairs, _ = measurement.matched(t, "u1")
    assert len(pairs) == 1
    return f, clamp.Schedule.prepare(t.data.mesh, pairs)


@pytest.mark.parametrize("direction", [1, -1])
def test_matched_clamp_recovers_closed_form_under_both_signs(direction):
    t = panel(direction)
    m = t.data.mesh
    f, s = system(t)
    p = np.ones(5) * t.data.info["duration"]
    s0 = clamp.simulate(f, m, p, s, ("z1",), "y1")
    assert all(s0.valid)
    reference, full, held = s0.held[0]
    k = np.arange(1, 61)
    assert np.max(abs(reference)) == 0
    assert full[1:] == pytest.approx(
        direction * (k * np.exp(1 - k) - (k + 1) * np.exp(-k)), abs=1e-5
    )
    assert held[1:] == pytest.approx(
        direction * (1 + np.exp(-k) - np.exp(1 - k)), abs=1e-5
    )
    witness = clamp.witness(s0.held[0], s.pairs[0], s0.error, direction)
    assert witness["pass"] and witness["growth"] > 0.1
    for bad in [0, -direction]:
        assert not clamp.witness(s0.held[0], s.pairs[0], s0.error, bad)["pass"]
    cut = s0.held[0].copy()
    cut[2] = cut[1]
    assert not clamp.witness(cut, s.pairs[0], s0.error, direction)["pass"]
    cut[2, 1:] += 1.0 * direction
    assert not clamp.witness(cut, s.pairs[0], s0.error, direction)["pass"]


def test_refuse_different_starts_invalid_actors_or_empty_pairs():
    t = panel()
    f, s = system(t)
    with pytest.raises(ValueError):
        clamp.Schedule.prepare(t.data.mesh, [])
    with pytest.raises(ValueError):
        clamp.Schedule.prepare(t.data.mesh, [replace(s.pairs[0], off=0)])
    with pytest.raises(ValueError):
        clamp.rate(f, [1, 1])
    with pytest.raises(ValueError):
        clamp.simulate(f, t.data.mesh, np.ones(5), s, ("y1",), "y1")
    t.data.mesh.batch.initials[0, 0] = 0.01
    with pytest.raises(ValueError):
        clamp.Schedule.prepare(t.data.mesh, s.pairs)
