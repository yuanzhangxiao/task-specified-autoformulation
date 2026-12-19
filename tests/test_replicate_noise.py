"""Independent readings of one realization identify two residual moments."""

import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.replicate_noise import ReplicateDesign, controls, estimate

DESIGN = ReplicateDesign(
    reader_ids=("left", "right"),
    same_realization=True,
    independent_centered_errors=True,
    equal_variance=True,
    forecast_fixed_before_measurement=True,
)


def test_paired_moments_retain_bias_and_signed_sampling_error():
    f = np.array([10.0, 12.0, 99.0, 14.0])
    # All four combinations of independent +/-1 errors with shared bias 3.
    a = f + 3 + [-1, 1, -1, 1]
    b = f + 3 + [-1, -1, 1, 1]
    assert estimate(f, a, b, design=DESIGN) == {
        "status": "estimated",
        "estimated_noise_variance": 1.0,
        "estimated_shared_second_moment": 9.0,
    }
    signed = estimate([10], [11], [9], design=DESIGN)
    assert signed["estimated_shared_second_moment"] == -1


@pytest.mark.parametrize(
    "design",
    [
        None,
        replace(DESIGN, same_realization=False),
        replace(DESIGN, reader_ids=("left", "left ")),
        replace(DESIGN, reader_ids=("", "right")),
        replace(DESIGN, equal_variance=False),
        replace(DESIGN, independent_centered_errors=False),
        replace(DESIGN, forecast_fixed_before_measurement=False),
    ],
)
def test_abstain_without_verified_design(design):
    assert estimate([0], [1], [2], design=design) == {
        "status": "unverified_design",
        "estimated_noise_variance": None,
        "estimated_shared_second_moment": None,
    }


@pytest.mark.parametrize("bad", [[], [1, 2], [[1]], [np.nan], [np.inf]])
def test_reject_invalid_readings(bad):
    with pytest.raises(ValueError):
        estimate([0], [1], bad, design=DESIGN)


def test_identical_single_observations_distinct_replicate_evidence():
    result = controls(276)
    assert json.loads(json.dumps(result, allow_nan=False)) == controls(276)
    single = result["single_reader"]
    assert single["status"] == "no_replicates"
    assert single["estimated_noise_variance"] is None
    assert single["estimated_shared_second_moment"] is None
    assert result["same_first_reader"]
    rows = result["scenarios"]
    assert rows[0]["estimated_noise_variance"] == 0
    assert {r["noise_variance"] for r in rows} == {0, 0.25, 0.5, 0.75, 1}
    for row in rows:
        assert row["first_reader_mse"] == single["first_reader_mse"]
        for key in ("noise_variance", "shared_second_moment"):
            assert row[f"estimated_{key}"] == pytest.approx(row[key], abs=0.025)
