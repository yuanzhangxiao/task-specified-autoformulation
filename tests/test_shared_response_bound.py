"""Projection checks for nonlinear effects and two separate training panels."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.shared_response_bound import independent, linked, prepare
from scripts.specification_contrast import whiten
from tests.test_history_certificate import _row, _spec


def _pair():
    spec = _spec()
    spec["graph"]["sources"]["z"].append("v")
    spec["formula"]["equations"]["z"] = "-exp(rate)*z+a*tanh(u**2)+v"
    rows = []
    for i, (u, v) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        row = _row(i, [u] * 4, [u * v] * 4)
        row["inputs"]["v"] = [v] * 4
        rows.append(row)
    return spec, rows


def test_independent_nonlinear_sources_and_interaction():
    spec, rows = _pair()
    b = prepare(spec, rows, {"y": 1})
    # Purely additive responses cannot explain the centered product.
    assert independent(b, 4) == pytest.approx(1 / 16)
    assert independent(b, 4, assessment=True) == pytest.approx(3 / 4)
    spec["formula"]["equations"]["z"] = "-exp(rate)*z+a*tanh(u**2)*sin(v)"
    assert independent(prepare(spec, rows, {"y": 1}), 4) == 0
    spec["formula"]["equations"]["z"] = "-exp(rate)*z+a*tanh(u+z)+v"
    assert independent(prepare(spec, rows, {"y": 1}), 4) == 0


def test_one_event_ambiguous_until_recovery_is_linked_to_fitting():
    spec, rows = _pair()
    assert independent(prepare(spec, rows[3:], {"y": 1}), 1, assessment=True) == 0
    blocks = prepare(spec, rows, {"y": 1}, n_fit=3)
    # Under y0-y1-y2+y3=0, a zero A error forces y3=0.
    assert linked(blocks, 3, 0, 0) == pytest.approx(3)
    # Nine A residuals of size 0.1 can absorb 0.3 at each of the three times.
    assert linked(blocks, 3, 0.01, 0) == pytest.approx(3 * (1 - 0.3) ** 2)
    assert linked(blocks, 3, 1, 0) == 0
    with pytest.raises(ValueError, match="fitting"):
        independent(blocks, 4, assessment=True)
    with pytest.raises(ValueError):
        linked(blocks, 3, -1, 0)


def test_dual_covers_shared_feasible_fit_on_irregular_correlated_events():
    s, rows = _pair()
    rng = np.random.default_rng(257)
    for row in rows:
        row["time"] = [0.0, 0.03, 1.0, 3.0]
        row["targets"]["y"] = [0.0, *rng.normal(size=3).tolist()]
    b = prepare(s, rows, {"y": 1}, n_fit=2)
    for length in [0, 0.05, 0.9, 1e3]:
        for _ in range(12):
            y = np.array([r["targets"]["y"][1:] for r in rows]).T
            # A valid prediction in the relaxed additive space.
            fit = rng.normal(size=(3, 4))
            fit[:, -1] = fit[:, 1] + fit[:, 2] - fit[:, 0]
            loss = np.mean((y[:, :2] - fit[:, :2]) ** 2)
            z = whiten(rows[0]["time"][1:], (y - fit)[:, 2:], 1.0, length * 3)
            assert linked(b, 2, loss, length) <= np.sum(z**2) + 1e-10


def test_mismatched_grids_and_splits_and_tiny_new_directions():
    s, rows = _pair()
    rows[0]["time"][-1] = 4
    assert linked(prepare(s, rows, {"y": 1}, n_fit=3), 3, 0, 0) == 0
    rows[0]["time"][-1] = 3
    rows[0]["inputs"]["v"][-1] = 1e-30
    assert independent(prepare(s, rows, {"y": 1}), 4) == pytest.approx(1 / 24)
    with pytest.raises(ValueError, match="train"):
        prepare(s, rows + rows, {"y": 1}, n_fit=4)
    s2 = deepcopy(s)
    s2["graph"]["initializers"]["z"]["scope"] = "trajectory"
    with pytest.raises(ValueError, match="Unsupported"):
        prepare(s2, rows, {"y": 1})
