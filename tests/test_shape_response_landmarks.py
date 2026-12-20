"""Evidence must recur in distinct designs under fixed other conditions."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.shape_response import landmarks as lm


def group():
    rows = []
    for i, k in enumerate([0, 1, 2, 3]):
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "targets": {"out": [0.0, 1.0, 0.8, 0.0, 2.0, 0.7, 0.0]},
                "inputs": {
                    "pulse": [0.0, float(k), 0.0, 0.0, 0.0, 0.0, 0.0],
                    "alt": [0.0] * 7,
                },
                "time": list(range(7)),
                "covariates": {},
                "auxiliaries": {},
            }
        )
    return rows


def test_missing_secondary_peak_and_unit_changes():
    a = [0.0, 1.0, 0.8, 0.0, 2.0, 0.7, 0.0]
    b = [0.0, 0.3, 0.6, 1.0, 2.0, 0.7, 0.0]
    for s in [1.0, -10.0]:
        cmp = lm.compare(
            np.arange(7) * 60.0, s * np.array(a) + 40.0, s * np.array(b) + 40.0, abs(s)
        )
        assert cmp["dominant_error"] == 0 and len(cmp["observed"]) == 2
        assert cmp["error"] and cmp["ordered_shifts"] is None and not cmp["timing_ok"]
    with pytest.raises(ValueError):
        lm.compare(np.arange(5), a, b, 1.0)


def test_matched_support_ignores_post_start_targets_and_repeats():
    rows = group()
    (fit,) = lm.support(rows)
    assert fit["matched"] == 3 and fit["events"]["train_2"]["onset"] == 0
    expected = deepcopy(rows)
    curves = [r["targets"] for r in expected]
    curves[1]["out"] = [0.0] * 7
    assert not lm.diagnose(rows, curves, {"out": 1.0}, fit)["eligible"]
    curves[2]["out"] = [0.0] * 7
    assert lm.diagnose(rows, curves, {"out": 1.0}, fit)["eligible"]
    assert lm.support(rows) == lm.support(expected)
    rows[1]["inputs"]["alt"][-1] = 1.0
    assert lm.support(rows) == []
    rows[1] = rows[2] | {"trajectory_id": "replicate"}
    assert lm.support(rows) == []
