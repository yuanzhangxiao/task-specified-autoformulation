"""Tests for independent dose timing and its localized gain control."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import check_insulin_rate_results as control
from tests.test_insulin_rate_recovery import _study


def test_dose_diagnostic_stays_local():
    study = _study()
    before = deepcopy(study)
    estimates = control.profile_dose(study)
    assert estimates["fixed"]["relative_rmse"] < 1e-12
    assert estimates["independent"]["relative_rmse"] < 1e-5
    assert before.anchor == study.anchor
    np.testing.assert_array_equal(before.insulin, study.insulin)
    study.insulin[:3] *= 2
    assert control.profile_dose(study) == estimates


def test_joint_projection_matches_the_contrast_and_honors_event_limits():
    base = np.zeros((2, 60))
    columns = np.zeros((2, 60, 3))
    columns[0, 30:, 0] = 1
    columns[1, 30:, 1] = 1
    columns[1, 35:45, 2] = 1
    truth = np.array([1.5, -2.0, 4.2])
    observed = base + columns @ truth
    scales = np.ones(2)
    z, calls = control.fit_gains(base, columns, observed, base, base, scales, scales)
    assert calls > 0
    np.testing.assert_allclose(z, truth, atol=1e-4)
    with pytest.raises(ValueError, match="Uninformative"):
        control.fit_gains(base, columns, base, base, base, scales, scales)
    with pytest.raises(ArithmeticError, match="Joint gain"):
        control.fit_gains(base, columns * 0, observed, base, base, scales, scales)


def test_disjoint_diagnostic_root_required(tmp_path):
    with pytest.raises(ValueError, match="Separate diagnostic"):
        control.run(tmp_path, tmp_path, tmp_path, tmp_path)
