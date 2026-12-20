"""The group-deletion approximation has an exact affine special case."""

import numpy as np
import pytest

from scripts.automatic_graphs import risk


def test_local_linearization_matches_leave_whole_event_out_for_affine_law():
    rng = np.random.default_rng(115)
    lengths = [6, 3, 8, 4]
    g = rng.normal(size=(sum(lengths), 3))
    truth = g @ np.array([2.0, -1.0, 5.0]) + rng.normal(size=len(g))
    start = np.ones(3)
    loss = risk.deletion(g @ start - truth, g, lengths)
    blocks = np.repeat(np.arange(len(lengths)), lengths)
    w = np.repeat(1 / np.sqrt(lengths), lengths)
    for i in range(len(lengths)):
        train = blocks != i
        x = np.linalg.lstsq(
            g[train] * w[train, None], truth[train] * w[train], rcond=None
        )[0]
        assert loss[i] == pytest.approx(np.mean((g[~train] @ x - truth[~train]) ** 2))
    assert loss == pytest.approx(
        risk.deletion(g @ start - truth, g * [1e-5, 1e6, 2.0], lengths)
    )
    with pytest.raises(ValueError):
        risk.deletion(truth, g, [5, 6])


def test_prefer_fewer_terms_when_paired_uncertainty_covers_difference():
    model = {"id": "small", "cost": 2, "deletion": [0.0, 2.0, 1.0, 1.0]}
    full = {"id": "full", "cost": 4, "deletion": [0.9] * 4}
    bad = {"id": "poor", "cost": 1, "deletion": [2.0] * 4}
    assert risk.compare([model, full, bad]) == {
        "chosen": "small",
        "minimum": "full",
        "comparable": ["small", "full"],
    }
    assert risk.compare([])["chosen"] is None
    with pytest.raises(ValueError):
        risk.compare([model | {"deletion": [np.nan, 1.0]}])
