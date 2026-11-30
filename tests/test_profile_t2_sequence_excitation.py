"""Check the exact bounded profile and paired extrema at observed times."""

import numpy as np
import pytest

from scripts import profile_t2_sequence_excitation as diagnostic


def test_shared_profile_optimum_and_lower_bound():
    basis = np.array([[0.0, 1.0, 2.0], [0.0, 2.0, 1.0]])
    assert diagnostic.nonnegative_amplitude(2.5 * basis, basis) == (2.5, 0.0)
    assert diagnostic.nonnegative_amplitude(-basis, basis) == (
        0.0,
        pytest.approx(np.mean(basis**2)),
    )
    assert diagnostic.nonnegative_amplitude(basis, basis * 0) == (
        0.0,
        pytest.approx(np.mean(basis**2)),
    )
    with pytest.raises(ValueError, match="finite"):
        diagnostic.nonnegative_amplitude(basis, np.full_like(basis, np.nan))


def test_peak_levels_distinguished_from_prediction_at_recorded_times():
    t = np.arange(6)
    y = [1.0, 5.0, 3.0, 1.5, 0.9, 1.0]
    d = diagnostic.peak_dip(t, y, 2, 3)
    assert (d["peak_time_before_observed_trough"], d["peak_level"]) == (1.0, 5.0)
    assert (d["trough_time_after_peak"], d["trough_level"]) == (4.0, 0.9)
    assert (d["at_observed_peak"], d["at_observed_trough"]) == (3.0, 1.5)
