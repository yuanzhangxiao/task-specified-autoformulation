"""Independent finite-dose estimates detect a bad response without threshold tuning."""

import numpy as np

from scripts.mechanism_effects import perturb, refinement
from tests.test_mechanism_effects_variations import linear


def constant(x):
    return {k: np.full((1, 1, 1), x) for k in perturb.OUTPUTS}


def test_three_doses_cancel_the_first_two_bias_terms():
    estimate, log = refinement.refine(lambda h: constant(3 + 1e4 * h - 1e10 * h**2))
    assert log[-1]["h"] == 2**-16
    for v in estimate.values():
        np.testing.assert_allclose(v, 3.0, atol=1e-11, rtol=0)


def test_nonfinite_gap_and_drift_do_not_create_false_agreement():
    estimate, log = refinement.refine(
        lambda h: constant(np.nan if h == 2**-14 else 1 / h)
    )
    assert log[0]["unavailable"] and estimate is None
    assert log[1]["h"] == 2**-22


def test_reference_is_used_only_after_convergence(monkeypatch):
    s = linear([1.0, 1.0], [-1.0, 2.0], [0.0, 1.0], [[-1.0, 3.0], [0.0, -2.0]])
    original = perturb.copies
    assert refinement.compare(s, 8)["outcome"] == "agree"

    def biased(system, steps):
        run = original(system, steps)

        def trial(h):
            a = run(h)
            a["via"] += 1.0
            return a

        return trial

    monkeypatch.setattr(perturb, "copies", biased)
    assert refinement.compare(s, 8)["outcome"] == "disagree"
    monkeypatch.setattr(perturb, "copies", lambda s, steps: lambda h: constant(np.nan))
    assert refinement.compare(s, 8)["outcome"] == "unresolved"
