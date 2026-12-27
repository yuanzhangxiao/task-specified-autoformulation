"""Explicit bounds can bind. A shape diagnostic never invents one."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.flow_verifier.features import Bound
from scripts.flow_verifier.quantities import Limit, Observations, together
from tests.test_flow_verifier_clamp import panel
from tests.test_independent_verifier_measurement import law


def test_predicate_and_measurement_disagree_without_silent_thresholds():
    t = panel()
    prompt = law() | {"target_sd": {"position": 0.01}}
    z = Observations.build(t, prompt, 4.0)
    pred = np.zeros((2, 1, 61))
    pred[:, 0, 1:12] = 2
    q = Limit.read(
        {
            "target": "y1",
            "feature": "peak",
            "lower": 1.3,
            "upper": 3.0,
            "role": "required",
        },
        t.brief.y,
    )
    outcome = z.verify(q, pred)
    assert outcome["status"] == "consistent"
    assert outcome["observed"] == "conflict"
    assert (
        z.verify(Limit("y1", Bound("peak", 1.3, 3, "forbidden")), pred)["status"]
        == "conflict"
    )
    with pytest.raises(ValueError):
        z.verify(q, pred[:1])
    with pytest.raises(ValueError):
        z.verify(replace(q, target="z1"), pred)
    with pytest.raises(ValueError):
        Observations.build(t, prompt, 0.0)
    pred[0, 0, 0] = 3
    with pytest.raises(ValueError):
        z.diagnostics(pred)
    assert together([]) == "unresolved"


def test_interpolated_target_values_and_predictions_are_never_measurements():
    t = panel()
    t.measured[4] = False
    prompt = law() | {"target_sd": {"position": 0.01}}
    pred = np.zeros((2, 1, 61))

    def check():
        return Observations.build(t, prompt, 4.0).diagnostics(pred)

    before = check()
    t.rows[0]["targets"]["position"][5] = 1e7
    pred[0, 0, 5] = 1e6
    assert check() == before
