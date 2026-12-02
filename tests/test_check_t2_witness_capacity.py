"""Check physical-call accounting and the unchanged initial equation in every arm."""

import numpy as np
import pytest

from autoformalism.research.witness_revision import Edit
from scripts import check_t2_witness_capacity as diagnostic
from tests.test_t2_saturating_meal_capacity import synthetic


@pytest.mark.parametrize("edit", [None, Edit("saturate", "x"), Edit("gate", "x", "y")])
def test_equal_calls_and_common_linear_start(edit, monkeypatch):
    exp = synthetic()
    start = np.zeros(6)
    exp.bounds = np.tile((-1, 1), (6, 1))
    seen = []

    def replay(instance, active_edit, x):
        assert active_edit == edit and instance is exp
        seen.append(x.copy())
        amount = 14 + 2 * x[0] + (x[-1] if edit else 0)
        return exp.y + amount * np.exp(-(((exp.t - 18) / 3) ** 2))

    monkeypatch.setattr(diagnostic, "simulate", replay)
    first = diagnostic.constrained_search(exp, edit, start, seed=9, budget=29)
    assert first["physical_evaluations"] == len(seen) == 29
    np.testing.assert_equal(seen[0], np.zeros(6 + (edit is not None)))
    assert first["rank"][1] <= 14 + 1e-6
    second = diagnostic.constrained_search(exp, edit, start, seed=9, budget=29)
    assert first == second


def test_common_start_must_retain_the_two_required_peaks_and_late_levels(monkeypatch):
    exp = synthetic()
    exp.bounds = np.tile((-1, 1), (6, 1))
    monkeypatch.setattr(diagnostic, "simulate", lambda *args: np.zeros_like(exp.y))
    with pytest.raises(ValueError, match="safeguards"):
        diagnostic.constrained_search(exp, None, np.zeros(6), seed=1, budget=1)
