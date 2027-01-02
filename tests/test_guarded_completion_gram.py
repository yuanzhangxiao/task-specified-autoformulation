from dataclasses import asdict

import numpy as np
import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.graph_completion import offers
from scripts.graph_completion.offers import process as term
from scripts.guarded_completion import certificate, gram
from scripts.information_revision.intervals import Intervals
from scripts.robust_transfer import solver
from tests.test_graph_completion_numeric import artificial


def test_gradients_and_exact_stored_boundary():
    g = Model(
        ("signed",),
        (
            term("y1", ("z1", "z1")),
            term("y1", ("u1", "z1"), drain=True),
            term("y1", ("u1", "u1")),
            term("y1", ("u1",)),
            term("y1", ()),
            term("y1", ("z1",)),
        ),
    )
    (block,), removed = gram.support(g, ("y1",))
    assert not removed
    rng = np.random.default_rng(384)
    x, bound = block.initialize([0.5, -0.4, -0.6, -1, 0, 0], 4.0)
    assert np.linalg.norm(x) > 0
    v = rng.uniform(-bound, bound, 6)
    for a in [x, v, np.zeros(6), np.full(6, bound)]:
        theta, j = block.image(a, 4.0)
        full = np.zeros(6)
        full[list(block.terms)] = theta
        assert np.max(abs(theta)) <= 4.0
        assert certificate.face(g, full, "y1")["verified"]
        d = (block.image(a + 1e-6 * v, 4.0)[0] - block.image(a - 1e-6 * v, 4.0)[0]) / (
            2e-6
        )
        assert np.allclose(d, j @ v, rtol=1e-6, atol=1e-8)


def test_rejects_unknown_ties_and_partial_support():
    with pytest.raises(ValueError, match="ties"):
        gram.support(
            Model(("signed",), (Flow(("-z1", "+y1"), "level", ("z1",), True),)), ("y1",)
        )
    g = Model(
        ("signed",),
        tuple(
            term("y1", pair)
            for pair in [
                ("z1", "z1"),
                ("u1", "u1"),
                ("u2", "u2"),
                ("u1", "u2"),
                ("u2", "z1"),
            ]
        ),
    )
    with pytest.raises(ValueError, match="incomplete"):
        gram.support(g, ("y1",))


def test_fitting_forced_zero_and_replaying_on_renamed_roles():
    p, model, point = artificial()
    # Force a linear source, impossible to retain without a constant.
    g = Model(model.hidden, (*model.flows, term("y1", ("u2",))))
    theta = point["result"]["theta"].copy()
    theta.insert(-1, -0.01)
    inp = {
        "model": asdict(g),
        "source": "polynomial",
        "addition": None,
        "result": {"theta": theta, "loss": 1.0},
    }
    assert not certificate.assess(p.data, inp)["verified"]
    offer, blocks, removed = gram.proposal(p.data, inp)
    assert removed == [5]
    assert offer.seed.model == offers.plain(model)
    fits = gram.solve(Intervals(p.data), offer, blocks)
    solver._check(p.data, offer.seed, fits)
    assert 0 < fits["work"]["calls"] <= 108 and fits["audits"]
    for result in fits["audits"]:
        assert certificate.assess(
            p.data, {"model": offer.seed.model, "result": result}
        )["verified"]
