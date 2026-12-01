"""Check selection, causal replay, and the bounded compact meal correction."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_compact_meal_response as compact
from tests.test_t2_meal_response_capacity import small_events


def test_joint_forward_selection_finds_independent_effects_and_stops_on_duplicates():
    x, _ = np.linalg.qr(np.random.default_rng(26).normal(size=(30, 3)))
    x = np.column_stack([x, x[:, 0], np.zeros(30)])
    selected = compact._select_terms([x, x], [3 * x[:, 0], x[:, 1]], 5)
    assert selected == [0, 1]
    assert compact._select_terms([x, x], [x[:, 0] * 0, x[:, 1] * 0], 5) == []


def _known_equation_rows():
    rows, ref = small_events()
    ep = {
        "protocol": compact.PROTOCOL,
        "reference": ref,
        "size": 4,
        "terms": ["meal_gate"],
        "centers": [],
        "scale": [1.0] * 8,
        "width": 1.0,
        "alpha": [0.7],
        "beta": [2.0],
    }
    out = [compact.predict(ep, r) for r in rows]
    for r, p in zip(rows, out, strict=True):
        r["targets"].update(p)
    return rows, ref


def test_compact_fit_replays_known_causal_equation_and_guards_parent():
    rows, ref = _known_equation_rows()
    ep = compact.fit(ref, rows[::-1], 4)
    assert ep["fit_ids"] == ["train_a", "train_b"]
    assert ep["coefficient_count"] and ep["coefficient_count"] <= 8
    work = ep["fit_work"]
    assert work["projection_iterations"] <= compact.ITERATION_CAP
    assert work["projection_rounds"] <= compact.ROUND_CAP
    larger = compact.fit(ref, rows, 8)
    assert (
        larger["fit_work"]["screened_terms"][: work["rank_steps"]]
        == work["screened_terms"]
    )
    before = compact.local.hist.sequence.predict(ref, rows[0])
    for k, p in compact.predict(ep, rows[0]).items():
        np.testing.assert_allclose(p, before[k], atol=1e-9)
    normal = compact.predict(ep, rows[1])
    assert np.sqrt(np.mean((normal["I"] - rows[1]["targets"]["I"]) ** 2)) < 0.5
    future = deepcopy(rows[1])
    for v in future["targets"].values():
        v[1:] = np.nan
    future["inputs"][compact.local.hist.sequence.base.MEAL][150:] = 1
    pred = compact.predict(ep, future)
    for k, v in pred.items():
        assert np.min(v) >= 0
        np.testing.assert_allclose(v[:150], normal[k][:150], atol=1e-9)


def test_cohort_checks_and_forecast_schema():
    rows, ref = small_events()
    with pytest.raises(ValueError, match="training cohort"):
        compact.fit(ref, rows[:1], 4)
    with pytest.raises(ValueError, match="training cohort"):
        compact.fit(ref, [*rows, rows[0]], 4)
    with pytest.raises(ValueError, match="training cohort"):
        compact.fit(ref, rows, 16)
    ep = compact.fit(ref, rows, 4)
    with pytest.raises(ValueError, match="source terms"):
        compact.predict(ep | {"terms": ["recorded_future_insulin"]}, rows[0])
    with pytest.raises(ValueError, match="parameters"):
        compact.predict(ep | {"scale": [0] * 8}, rows[0])
    rows[0]["targets"]["I"][12] = -1
    with pytest.raises(ValueError, match="positive training insulin"):
        compact.fit(ref, rows, 4)
