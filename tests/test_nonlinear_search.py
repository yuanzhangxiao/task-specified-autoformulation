"""Check pruning separately from continuous optimum certification."""

from dataclasses import replace

import numpy as np
import pytest

from scripts import nonlinear_response as response
from scripts.nonlinear_search import audit, continuous, grid, local
from tests.test_nonlinear_response import example


def test_known_optimum_between_grid_points_and_monotone_certificate():
    d = response.prepare(example(), "u", "y")
    z = response.memory(d.t, d.x, 1.85)
    g = z / (0.4 + z)
    # Duplicated events with opposite residuals cannot both be exact.
    twice = replace(
        d,
        x=np.vstack([d.x, d.x]),
        t=np.vstack([d.t, d.t]),
        b=np.r_[3 * g + 0.2, 3 * g - 0.2],
    )
    trial = continuous(twice, 0.001, 4097)
    assert trial["lower"] <= 0.04 <= trial["loss"] + 1e-14
    assert trial["met"] and trial["gap"] <= 0.001
    history = np.array(trial["trace"])
    assert np.min(np.diff(history[:, 1])) >= 0
    assert np.max(np.diff(history[:, 2])) <= 0
    assert local(twice)["loss"] >= trial["lower"]
    assert not continuous(twice, 0, 1)["met"]


def test_ties_and_exhaustive_replay():
    d = response.prepare(example(), "u", "y")
    full = grid(d, 64, prune=False)
    quick = grid(d, 64, prune=True, tile=2)
    assert audit(full, quick)["full"]["profiles"] == 65**2
    with pytest.raises(ValueError, match="Different"):
        audit(full, (dict(quick[0], gain=100), *quick[1:]))
    flat = replace(d, b=np.zeros_like(d.b))
    r = audit(grid(flat, 16, prune=False), grid(flat, 16, prune=True))
    assert r["skipped"] == 0 and r["screen"]["log2_k"] == -6
    with pytest.raises(ValueError):
        grid(d, 7, prune=True)
    with pytest.raises(ValueError):
        continuous(d, -1, 2)
