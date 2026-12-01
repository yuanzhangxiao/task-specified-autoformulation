"""Validate grouped deletions, causal prediction, and the fitting-only ordering."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import prune_t2_guarded_meal as prune
from tests.test_t2_meal_history_fits import _events


def test_pruned_decoder_and_importance_reproduce_direct_group_deletions():
    parent, rest, meal = _events()
    rows = [rest, meal]
    ep = prune.local.fit(parent, rows, 96)
    c = prune.CachedForecast(ep, rows)
    ids = [r["trajectory_id"] for r in rows]
    var = dict.fromkeys(prune.guard.TARGETS, 1.0)
    rank, impacts = prune.rank_centers(c, ids, var)
    assert len(rank) > 1
    assert sorted(rank) == list(range(len(ep["alpha"])))
    assert sorted(impacts, reverse=True) == [impacts[j] for j in rank]
    whole = prune.predict(ep, meal)
    j = rank[0]
    retained = rank[1:]
    smaller = prune.subset(ep, retained)
    assert len(smaller["centers"]) == len(impacts) - 1
    assert smaller["alpha"] == [ep["alpha"][i] for i in sorted(retained)]
    new = prune.predict(smaller, meal)
    batched = c.prefix(retained)
    for t in whole:
        np.testing.assert_allclose(new[t], batched[t][1], rtol=1e-9, atol=1e-9)
    # Averaged equally over the two outputs and both schedules.
    expected = sum(np.mean((whole[k][1:] - new[k][1:]) ** 2) for k in ("I", "U")) / 4
    assert impacts[j] == pytest.approx(expected, abs=1e-9)
    fasting = prune.subset(ep, [])
    for t, arr in prune.predict(fasting, meal).items():
        np.testing.assert_allclose(arr, c.prefix([])[t][1], rtol=1e-9, atol=1e-9)
    with pytest.raises(ValueError, match="fitting"):
        prune.rank_centers(c, list(reversed(ids)), var)
    with pytest.raises(ValueError, match="indices"):
        prune.subset(ep, [0, 0])


def test_unobserved_future_targets_cannot_change_predictions_or_rank():
    parent, rest, meal = _events()
    ep = prune.local.fit(parent, [rest, meal], 96)
    inputs = [rest, meal]
    masked = deepcopy(inputs)
    for row in masked:
        for a in row["targets"].values():
            a[1:] = np.nan
    ids = [r["trajectory_id"] for r in inputs]
    var = dict.fromkeys(prune.guard.TARGETS, 1.0)
    a = prune.rank_centers(prune.CachedForecast(ep, inputs), ids, var)
    b = prune.rank_centers(prune.CachedForecast(ep, masked), ids, var)
    assert a == b
