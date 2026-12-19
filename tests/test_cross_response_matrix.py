"""Analytic ramp, filtering, conservation and nonlinear refusal."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.cross_response import audit, controls, matrix, measure, structure


def test_independent_affine_replay_including_filter():
    model, rows, _ = controls.fixture(4.0)
    report, curves = audit.baseline(model, rows)
    p = measure.priorities(report)[0]
    child = structure.expand(model, rows, p, p["driver"], "filtered", 4.0)
    gain = child["spec"]["revision"]["free"][-1]
    theta = child["fit"]["parameters"] | {"g": 0.0, gain: -0.28}
    known = structure.bind(child, child["spec"], theta, "known")
    curves = matrix.simulate(known, rows)
    for c in curves:
        for name, y in c["predicted"].items():
            np.testing.assert_allclose(y, c["observed"][name], atol=1e-11, rtol=1e-11)
    assert (
        max(matrix.discrepancy(model, rows, audit.baseline(model, rows)[1]).values())
        < 1e-10
    )


def test_no_implicit_linearization():
    model, rows, _ = controls.fixture(0.0)
    spec = deepcopy(model["spec"])
    spec["formula"]["equations"]["indicator"] = "j*force*force"
    nonlinear = structure.bind(model, spec, model["fit"]["parameters"], "quadratic")
    with pytest.raises(ValueError, match="affine replay"):
        matrix.simulate(nonlinear, rows)
    with pytest.raises(ValueError, match="train"):
        matrix.simulate(model, [rows[0] | {"trajectory_id": "test_dummy"}])
