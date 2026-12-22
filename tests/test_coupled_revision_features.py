"""Post-selection diagnostics keep the measured times fixed across revisions."""

from __future__ import annotations

import pytest

from scripts.coupled_revision import features


def example():
    row = {
        "time": [0, 1, 2, 3, 4, 5, 6],
        "id": "any",
        "observed": {"x": [1, 7, 6, 2, 8, 5, 1]},
        "forecast": {
            "A": {"x": [1, 7, 6, 2, 8, 5, 1]},
            "B": {"x": [1, 7, 2, 6, 8, 5, 1]},
        },
    }
    flags = {
        "observed_max_time": 4,
        "predicted_max_time": 4,
        "observed_pair": {"indices": [1, 3, 4], "times": [1, 3, 4], "depth": 5},
        "predicted_pair": {"times": [1, 2, 4], "depth": 5},
        "reversal_retained": True,
    }
    return row, flags


def test_the_same_predicted_depth_at_a_different_time():
    row, flags = example()
    b = features._compare(row, "x", "task", "B", flags, 1.0)
    assert b["drop_at_predicted_times"] == b["observed_drop"] == 5
    assert b["drop_at_observed_times"] == 1
    assert b["retained"]
    summary = features.aggregate([b | {"arm": k} for k in features.ARMS])
    assert summary["B"]["weak_aligned"] == 1 and summary["B"]["weak_peak"] == 0
    assert not features.smallest_retained_drop([b])


def test_timing_uses_event_duration_and_counts_flat_peaks_separately():
    row, flags = example()
    row["forecast"]["B"]["x"][5] = 9
    flags.update(predicted_max_time=5, predicted_pair=None, reversal_retained=False)
    b = features._compare(row, "x", "task", "B", flags, 2)
    assert b["abs_timing_fraction"] == 1 / 6 and b["abs_peak_level_sd"] == 0.5
    row["observed"]["x"][5] = 8
    flags.update(observed_pair=None)
    b = features._compare(row, "x", "task", "B", flags, 2)
    assert not b["interior_unique"] and b["abs_timing_fraction"] is None
    assert b["abs_end_error_sd"] == 0


@pytest.mark.parametrize("invalid", ["maximum", "retained", "indices"])
def test_feature_mismatch_is_never_silently_reported(invalid):
    row, flags = example()
    if invalid == "maximum":
        flags.update(observed_max_time=5)
    elif invalid == "retained":
        flags.update(reversal_retained=False)
    else:
        flags["observed_pair"]["indices"][1] = 2
    with pytest.raises(ValueError, match="Inconsistent"):
        features._compare(row, "x", "task", "B", flags, 1.0)
