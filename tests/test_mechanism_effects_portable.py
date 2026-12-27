"""Full-precision offline model replay with no access to original manifests."""

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

from scripts.mechanism_effects import portable, replay, system, variations
from scripts.process_evidence.coordinates import Link
from tests.test_mechanism_effects_system import record
from tests.test_mechanism_effects_variations import linear
from tests.test_process_evidence_coordinates import varying


def check(s):
    law = portable.record(s)
    forcing = (s.sizes, s.delta, s.left[: len(s.u)], s.right[: len(s.u)])
    archived = variations.integrate(s, s.fine)
    y = replay.integrate(law, forcing, s.fine)
    dy = replay.integrate(law, forcing, s.fine, derivatives=True)
    np.testing.assert_allclose(y, archived.predictions, atol=1e-12)
    np.testing.assert_allclose(dy, archived.free[0, :, : len(s.delta)], atol=1e-12)


def test_discrete_map_derivative_and_fixed_preparation():
    check(linear([4], [-0.4], [3], [[-1.1]]))
    brief, _, data = varying()
    law = Link("odds", "ratio", "mixed", 2.0, "u1", "y1")
    s = system.fitted(brief, data.mesh, record(law, np.ones(len(law.names))))
    check(s)
    left, right = s.left.copy(), s.right.copy()
    left[-1, 1] += 1
    right[-1, 0] += 1
    with pytest.raises(ValueError, match="Changing preparation"):
        portable.record(replace(s, left=left, right=right))


@pytest.mark.parametrize(
    "bad",
    [
        ["bad_op", 0],
        ["add", 0, -1],
        ["div", 0],
        ["inv", 1],
        ["state", 2],
        ["port", True],
        ["number", float("nan")],
    ],
)
def test_untrusted_equation_cannot_reference_unknown_ports_or_execute_code(bad):
    model = {"terms": [["port", 0], bad], "outputs": [1], "rates": [1]}
    with pytest.raises(ValueError):
        replay.bind(model, ca.SX.sym("x"), ca.SX.sym("driver"))


def test_schedule_with_different_lengths_uses_scaled_steps_and_no_outcomes():
    grid = replay.schedule(
        {
            "names": {"p": "input"},
            "u": ["p"],
            "units": {"scale": {"input": 2.0}, "duration": 0.5},
        },
        [
            {"time": [0, 0.25, 0.5], "inputs": {"input": [4.0, 3.0, 0.0]}},
            {"time": [0, 2], "inputs": {"input": [1.0, 1.0]}},
        ],
    )
    record = {
        "terms": [["port", 0], ["state", 0]],
        "rates": [0],
        "outputs": [1],
        "initial": [[0.0, 3.0]],
        "prepared": [],
    }
    np.testing.assert_allclose(replay.integrate(record, grid, 4), [[0.875, 1.25, 5.0]])
    np.testing.assert_allclose(
        replay.integrate(record, grid, 4, True), [[0.5, 1.0, 4.0]]
    )
    with pytest.raises(ValueError):
        replay.integrate(record | {"initial": [[3.0]]}, grid, 4)
