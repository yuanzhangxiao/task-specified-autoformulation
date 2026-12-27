"""Test held, propagated and restored perturbations without differentiating."""

import numpy as np
import pytest

from scripts.mechanism_effects import perturb as p
from scripts.mechanism_effects import system, variations
from scripts.process_evidence.coordinates import Link
from tests.test_mechanism_effects_system import record
from tests.test_mechanism_effects_variations import linear
from tests.test_process_evidence_coordinates import varying


def test_copy_and_step_selection_are_separate_from_the_tangent():
    s = linear([1.0, 1.0], [-1.0, 2.0], [0.0, 1.0], [[-1.0, 3.0], [0.0, -2.0]])
    v = variations.integrate(s, 8)
    copies = p.copies(s, 8)
    with pytest.raises(ValueError):
        copies(0)
    check = p.check(s, 8, v)
    assert max(check["errors"].values()) < 1e-8
    assert check["outcome"] == "agree"
    assert check["history"][-1]["h"] == 2**-16
    v.via[0, 0, -2] += 10
    assert p.check(s, 8, v)["outcome"] == "disagree"


def test_nonfinite_copy_keeps_unavailable_result():
    result, trace = p.converge(lambda h: {k: np.array([[[np.nan]]]) for k in p.OUTPUTS})
    assert result is None and len(trace) == len(p.POWERS)


def test_algebraic_copies_perturb_only_current_input():
    b, _, data = varying()
    law = Link("odds", "log", "linear", 2.0, "u1", "y1")
    s = system.fitted(b, data.mesh, record(law, [0.1, 0.2, -0.6, 0.25, 0.2]))
    check = p.check(s, 8, variations.integrate(s, 8))
    assert check["outcome"] == "agree" and check["errors"]["frozen"] < 1e-6
