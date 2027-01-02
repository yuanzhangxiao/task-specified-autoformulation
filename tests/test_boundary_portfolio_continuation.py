"""The coefficient diagnostic cannot move the prior before sharing its start."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.boundary_portfolio import continuation as k
from scripts.graph_completion import offers
from scripts.guarded_completion import gram
from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import features, fit
from tests.test_graph_completion_numeric import artificial


def test_conditioned_start_reverses_ridge():
    prob, _, initial = artificial(repeated=True)
    t = prob.data
    start, blocks, _ = gram.proposal(t, initial | {"source": "new"})
    f = offers.check_flow(t, start)
    coords = gram.Map.make(t, f, start, blocks)
    adjusted = replace(
        start, seed=replace(start.seed, theta=coords.image(coords.x)[0].tolist())
    )
    old, error = k.coordinates(t, f, adjusted, blocks)
    assert error < 1e-13 and blocks
    vector = old.image(old.x)[0]
    assert np.allclose(adjusted.seed.theta, vector, rtol=1e-13, atol=1e-13)
    with pytest.raises(ValueError, match="Repeated"):
        k.coordinates(t, f, adjusted, [blocks[0], blocks[0]])
    wrong = deepcopy(adjusted)
    wrong.seed.theta[blocks[0].terms[0]] = 0.0
    with pytest.raises(np.linalg.LinAlgError):
        k.coordinates(t, f, wrong, blocks)
    waves = features.Waves(Intervals(t))
    ref = fit.Reference.measure(t, waves, initial)
    for name in k.LOSSES.values():
        job = k.solve(t, f, old, waves, ref, name)
        k.solver._check(t, adjusted.seed, job)
        assert job["objective"] == name and 0 < job["work"]["calls"] <= 108
        assert job["best_stable"] <= job["first_stable"]


def test_compare_matched_losses_and_identity():
    initial = {
        "source": "fixture",
        "addition": None,
        "model": {},
        "result": {
            "theta": [1.0],
            "per_target": [1.0],
            "per_event": [1.0],
            "loss": 1.0,
        },
        "response": {"whole": {"mean_sq_error": 0.5}},
        "shape": {"mse": 0.25},
    }
    seed = {"addition": None, "model": {}, "theta": [20.0]}
    recipe = {
        "offer": {"kind": "fixture", "square": None, "seed": seed, "score": 0.0},
        "blocks": [],
    }
    proposal, blocks = k.offer(initial, recipe)
    assert proposal.seed.theta == [1.0] and not blocks and seed["theta"] == [20.0]
    with pytest.raises(ValueError, match="offer"):
        k.offer(initial | {"source": "other"}, recipe)
    marks = k.measures(initial, fit.Reference(1.0, (1.0,), 1.0, 0.25))
    assert marks["levels"] == 1.125 and marks["joint"] == marks["merit"] == 1.1875
    assert k.measures(initial, fit.Reference(0.1, (0.1,), 0.1, 0.25))["joint"] > 2
    assert not k.better(0.25, 0.25 + 1.0e-11)
    assert k.better(0.25, 0.25 + 1.0e-9)
