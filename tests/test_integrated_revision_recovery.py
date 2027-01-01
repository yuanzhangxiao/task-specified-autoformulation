"""Numerical objective and derivative checks, independent of any task packet."""

from typing import ClassVar

import numpy as np
import pytest

from scripts.feedback_paths import graph
from scripts.information_revision import ranking, recovery
from scripts.information_revision.evidence import Evidence
from scripts.robust_transfer import solver
from scripts.robust_transfer.surgery import Seed
from tests.test_protected_functions_routes import matched_problem


def test_barrier_finite_differences_ragged_and_interior():
    rng = np.random.default_rng(20270101)
    e = rng.normal(size=(3, 13))
    d = rng.normal(size=(3, 13, 7))
    sizes = np.array([5, 2, 6])
    limit = np.array([0.01, 1.55, 0.05, 0.65])
    v, j = recovery.protection(sizes, e, d, limit)
    assert v.shape == (6,)
    assert j.shape == (6, 7)
    assert (v > 0).any() and (v == 0).any()
    for i in range(7):
        shift = d[:, :, i] * 1e-6
        a, b = [
            recovery.protection(sizes, e + eps, d, limit)[0] for eps in (shift, -shift)
        ]
        np.testing.assert_allclose((a - b) / 2e-6, j[:, i], atol=1e-9)
    with pytest.raises(ValueError):
        recovery.protection(sizes, e, d[:, 1:], limit)


def test_private_includes_transitive_inputs_shared_width_and_initial():
    # z1 → y2. y1 is private unless it feeds the protected state too.
    class Field:
        count = 7
        widths: ClassVar[dict] = {0: 4}
        states = ("y1", "y2", "z1")
        initials: ClassVar[dict] = {2: 5}
        model = graph.Model(
            ("signed",),
            (
                graph.Flow(("+z1",), "sat", ("u1",)),
                graph.Flow(("+y1",), "level", ("u2",)),
                graph.Flow(("+y2",), "level", ("z1",)),
                graph.Flow(("-y1", "-y2"), "level", ("u2",)),
            ),
        )

    mask = recovery.isolated(Field, {"target": "y1"}, ["y2"])
    assert mask.tolist() == [False, True, False, False, False, False, True]


def test_recovery_has_true_objective_and_replayed_checkpoint():
    p, _, parent = matched_problem()
    ev = Evidence(p.data)
    s = Seed(**ranking.choose(p, ev, parent)["seeds"][0])
    for slot in [0, 2]:
        r = recovery.run(ev, parent, [], s, slot)
        assert r["method"]["paired"] == (slot == 2)
        solver._check(p.data, s, r)
        assert min(v["loss"] for v in r["audits"] if not v["issues"]) < 1e-6
        assert r["work"]["calls"] <= 108
        assert r["work"]["audits"] <= 2
        assert r["method"]["convergence"] == "local_termination"
    with pytest.raises(ValueError):
        recovery.run(ev, parent, [], s, 3)
