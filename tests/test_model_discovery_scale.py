"""Scaling is a statement about all inputs. Check it on unrelated vector fields."""

import math
from dataclasses import asdict

import numpy as np
import pytest

from scripts.feedback_paths import graph, integrate, questions
from scripts.independent_verifier import training
from scripts.model_discovery import scale
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator


@pytest.mark.parametrize("shape", questions.FUNCTIONS)
def test_vector_field_transport_with_an_offset_and_repeated_factor(shape):
    m = graph.Model(
        ("signed",),
        (
            graph.Flow(("+z1",), "level", ("u1",)),
            graph.Flow(("-z1",), "level", ("z1",)),
            graph.Flow(("+y1",), shape, ("z1", "y1", "z1"), True),
        ),
    )
    field = integrate.Field.build(brief(), m)
    theta = np.linspace(0.3, 0.9, field.count)
    theta[-1] = -0.2
    exp = scale.exponents(field, theta, {"z1"})
    assert exp[0] == 1 and exp[-1] == 1 and exp[2] == (-2 if shape == "level" else -1)
    r = 1.71
    x = np.array([0.6, -0.45])
    u = np.array([0.7, 0.2])
    a = np.asarray(field.rhs(x, u, theta)).ravel()
    b = np.asarray(field.rhs(x * [1, r], u, theta * (r**exp))).ravel()
    np.testing.assert_allclose(a * [1, r], b, atol=1e-14)


def test_shared_nonzero_flow_ties_units_but_unshared_ones_do_not():
    m = graph.Model(
        ("zero", "stock"),
        (
            graph.Flow(("+z1",), "level", ("u1",)),
            graph.Flow(("-z1", "+z2"), "level", ("z1",)),
            graph.Flow(("-z2", "+y1"), "level", ("z2",)),
        ),
    )
    field = integrate.Field.build(brief(), m)
    p = np.ones(field.count)
    assert scale.components(m, p[:3]) == ([], ["z1", "z2"])
    with pytest.raises(ValueError, match="shared"):
        scale.exponents(field, p, {"z2"})
    p[2] = 0.0
    assert scale.components(m, p[:3]) == ([["z1", "z2"]], [])
    assert scale.exponents(field, p, {"z1", "z2"})[0] == 1
    with pytest.raises(ValueError, match="hidden"):
        scale.exponents(field, p, {"y1"})


def test_concrete_doubling_and_truncation_by_fit_bounds():
    rows, m = oscillator()
    t = training.Training.prepare(brief(), rows)
    row = {
        "option": {"model": asdict(m)},
        "result": {"theta": [0.8, 0.5, -0.6, 0.7, 0.1]},
    }
    a = scale.audit(t, row)["groups"][0]
    assert a["max_output_change_sd"] < 1e-12 and a["hidden_change"]["z1"] > 0
    assert a["rescaled"] == [0.8, 0.5, -0.3, 1.4, 0.1]
    limits = scale.log_interval(
        *map(np.array, ([1.0, -1.0], [1, -2], [0.1, -4.0], [2.0, 3.0]))
    )
    assert math.exp(limits["log_min"]) == pytest.approx(0.5)
    assert math.exp(limits["log_max"]) == pytest.approx(2.0)
    assert (
        scale.audit(t, {"option": {"readout": {}}})["status"]
        == "outside_process_grammar"
    )
