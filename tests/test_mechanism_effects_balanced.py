"""Feed the coupled solution into the partition when separate paths are unstable."""

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

from scripts.mechanism_effects import balanced, routes, system
from scripts.process_evidence.coordinates import Link
from tests.test_mechanism_effects_precision import fragile
from tests.test_mechanism_effects_system import record
from tests.test_mechanism_effects_variations import linear
from tests.test_process_evidence_coordinates import varying


def test_stable_response_and_unstable_parts():
    s = fragile()
    result = balanced.compare(s, 16)
    assert result["agrees"] and max(result["errors"].values()) < 1e-12


def test_unavailable_comparison_is_retained(monkeypatch):
    actual = balanced.integrate

    def bad(s, n):
        row = actual(s, n)
        row["internal"][0, 0, 0] = np.nan
        return row

    monkeypatch.setattr(balanced, "integrate", bad)
    assert not balanced.compare(fragile(), 8)["agrees"]


def test_well_scaled_multisource_equivalence():
    base = linear([1, 1], [0.5, 0.25], [1, 0], [[-1, 0], [1, -2]])
    u = ca.SX.sym("u", 2)
    values = np.vstack((base.left, -base.left))
    s = replace(
        base,
        u=("u", "v"),
        signals=u,
        left=values,
        right=values,
        rhs=ca.substitute(base.rhs, base.signals, u[0]) + ca.vertcat(0, u[1], 0),
    )
    one = routes.integrate(s, routes.lift(s), 4)
    two = balanced.integrate(s, 4)
    for k, x in one.items():
        np.testing.assert_allclose(x, two[k], atol=1e-13)


def test_readout_has_no_measured_dynamic_intermediate():
    b, _, data = varying()
    law = Link("odds", "log", "linear", 2.0, "u1", "y1")
    s = system.fitted(b, data.mesh, record(law, [0.1, 0.2, -0.6, 0.3, 0.2]))
    with pytest.raises(ValueError, match="algebraic"):
        balanced.integrate(s, 8)
