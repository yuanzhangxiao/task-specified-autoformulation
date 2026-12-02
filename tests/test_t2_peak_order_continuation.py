"""Peak/valley evidence and parameter-preserving budgeted continuations."""

import numpy as np
import pytest

from scripts import t2_peak_order_continuation as order
from tests.test_t2_paired_peak_delay_fits import fixture


def shape(values):
    t = np.arange(0, 101, dtype=float)
    i = np.interp(t, *zip(*values, strict=True))
    y = np.stack((np.full_like(i, 100), i, np.ones_like(i) * 2), axis=1)[None, ...]
    row = {
        "time": t,
        "inputs": {order.base.ode.MEAL: ((t >= 2) & (t <= 7)).astype(float)},
    }
    return row, y


def test_contrasts_detect_inverted_first_second_peak_and_merged_valley():
    row, y = shape([(0, 20), (20, 65), (40, 30), (60, 55), (100, 20)])
    groups = order.contrasts([row], y)
    peak = groups["peak_height"]
    anchors = list(zip(peak.later, peak.earlier, strict=True))
    for pair in ((20, 40), (60, 40), (20, 60)):
        assert pair in anchors
    assert all(np.allclose(r, 0) for r in order.order_residuals(groups, y))
    pred = y.copy()
    pred[0, [20, 40, 60], 1] = [55, 53, 65]
    errors = order.order_residuals(groups, pred)[0]
    assert all(
        abs(errors[anchors.index(p)]) > 0 for p in ((20, 40), (60, 40), (20, 60))
    )


def test_single_peak_limb_detects_spurious_rebound_and_weights_events_equally():
    row, y = shape([(0, 20), (25, 60), (100, 20)])
    row2, y2 = shape([(0, 20), (40, 65), (60, 30), (75, 55), (100, 20)])
    groups = order.contrasts([row, row2], np.concatenate([y, y2]))
    pred = np.concatenate([y, y2])
    pred[0, 56:69, 1] += 40
    limb = groups["limb_order"]
    residual = order.order_residuals(groups, pred)[1]
    assert np.max(residual[limb.event == 0]) > 0
    assert np.all(residual[limb.event == 1] == 0)
    for g in groups.values():
        np.testing.assert_allclose(
            [np.sum(g.weights[g.event == e] ** 2) for e in (0, 1)], [0.5, 0.5]
        )


def test_one_call_preserves_primary_parameters_and_forbids_rerecovery_or_other_rows():
    row, ref = fixture()
    ep = order.base.fit(ref, [row], "absorption", budget=3)
    for use in (True, False):
        replay = order.fit(ep, [row], use_peak_order=use, budget=1)
        assert replay["parameters"] == ep["parameters"]
        assert replay["nfev"] == replay["budget"] == 1
        assert replay["objective"] == replay["start_objective"]
        if not use:
            assert replay["objective"] == pytest.approx(ep["objective"], abs=1e-14)
            assert not replay["contrast_counts"]
        with pytest.raises(ValueError, match="primary endpoint"):
            order.fit(replay, [row], budget=1)
    with pytest.raises(ValueError, match="training cohort"):
        order.fit(ep, [row | {"trajectory_id": "validation_001"}], budget=1)
    with pytest.raises(ValueError, match="continuation budget"):
        order.fit(ep, [row], budget=0)
