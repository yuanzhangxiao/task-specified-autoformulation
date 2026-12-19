"""Synthetic controls are separate from both identification and the official data."""

import numpy as np
import pytest

from autoformalism.research import common_admission, integrated_forecast
from scripts.cross_response import audit, controls, measure, policy, structure
from scripts.graph_release import protected


def test_ramp_integral_and_three_synthetic_settings():
    t = np.array([0.0, 0.1, 1.0, 2.0, 6.5])
    assert controls.exact(t, t, 1.0) == pytest.approx(0.5 * t * t - t + 1 - np.exp(-t))
    for cfg in [{"correct": True}, {"confounded": True}, {}]:
        model, train, held = controls.fixture(0, **cfg)
        assert {r["trajectory_id"] for r in train}.isdisjoint(
            r["trajectory_id"] for r in held
        )
        ref, _ = audit.baseline(model, train)
        assert protected.review(model, train)["admissible"]
        assert not common_admission.assess(
            model["contract"], model["spec"], model["fit"], train
        )["reasons"]
        if not cfg:
            assert measure.counts(ref)["clean_reversals"] == 1
            assert controls.challenge(model, held)["passed"] == 4
        else:
            assert not measure.priorities(ref)


def test_projection_on_a_known_lag_can_predict_new_schedules():
    m, train, new = controls.fixture(4.0)
    ref, curves = audit.baseline(m, train)
    (pair,) = measure.priorities(ref)
    child = structure.expand(m, train, pair, pair["driver"], "filtered", 4.0)
    fit = policy._project(child, train, curves, ref, pair)
    winner = fit["model"]
    assert audit.inspect(winner, train, m, ref, pair)["eligible"]
    assert controls.challenge(winner, new)["passed"] == 8
    with pytest.raises(ValueError):
        integrated_forecast.predict(winner, new)
