"""Independent propagation, continuous sensitivity and changed artifacts."""

import numpy as np
import pytest

from scripts.pathway_assessment import checks, conditional, verify
from tests.test_pathway_conditional import _panel


def test_refinement_uses_only_fitting_events():
    p = _panel()
    saved = conditional.fold(p, 2, size=9)
    result = verify.verify_omission(p, 2, saved)
    for arm, values in result.items():
        assert values["max_absolute_disagreement"] < 1e-12
        assert values["refined"]["train_mse"] <= saved[arm]["law"]["train_mse"] + 1e-12
    saved["current"]["predicted"][0] += 1
    with pytest.raises(ArithmeticError, match="check"):
        verify.verify_omission(p, 2, saved)


def test_serial_grid_and_independent_integrator():
    p = _panel()
    t = p.times**1.1
    p2 = conditional.Panel(t, p.signals, p.response, p.regulator)
    z = verify.propagated(t, p.signals["x"], 0.87, 0.72)
    other = conditional._waves(p2, "x", np.array([0.87]), 0.72)
    np.testing.assert_allclose(z.ravel(), other.ravel(), atol=1e-11)


def test_richer_arguments_can_only_lower_the_exact_error():
    c = checks.curves(_panel())
    for a, b in zip(
        c["current"]["profile"], c["regulator_history"]["profile"], strict=True
    ):
        assert a["error"] >= b["error"] - 1e-12
