"""Check the synthetic ODE control, alias identifiability and selection boundary."""

import numpy as np
import pytest

from scripts import check_equation_shape_nomination as study


def test_lag_matches_analytic_step_and_superposition():
    t = np.arange(1.0, 97)
    expected = 1 - (9 * np.exp(-t / 9) - 4 * np.exp(-t / 4)) / 5
    drives = np.stack([np.ones_like(t), 2 * np.ones_like(t)])
    np.testing.assert_allclose(
        study.filtered(drives), [expected, 2 * expected], atol=1e-12
    )


def test_exact_alias_does_not_imply_identification():
    x, y = study.cohort("aliased_first", 0)
    np.testing.assert_array_equal(x[0], x[1])
    gains = study.linear_gains(x[:, : study.FITTING], y[: study.FITTING])
    assert gains[0] == gains[1]
    terms = study.profiles(x[:, : study.FITTING], y[: study.FITTING], gains)
    np.testing.assert_array_equal(
        terms[study.KEYS[0]].losses, terms[study.KEYS[1]].losses
    )
    result = study.trial("aliased_first", 0)
    assert result["decision"] == "retain_linear" or result["tied_best_edits"] == list(
        study.KEYS
    )
    with pytest.raises(ValueError, match="registered law"):
        study.cohort("bad", 5)


def test_held_outputs_change_scores_only(monkeypatch):
    law, seed = "saturate_first", 0
    before = study.trial(law, seed)
    x, y = study.cohort(law, seed)
    y[study.FITTING :] += 2
    monkeypatch.setattr(study, "cohort", lambda *_: (x, y))
    after = study.trial(law, seed)
    changes = {k for k in before if before[k] != after[k]}
    assert changes == {"held_parent_mse", "held_selected_mse"}
