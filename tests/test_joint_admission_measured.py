"""Signal names are irrelevant. Signed input values can never set a sign prior."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths import graph
from scripts.flow_verifier import engine
from scripts.graph_completion import offers as fixed
from scripts.independent_verifier.training import Training
from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import edits, measured, menu
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import models
from tests.test_flow_verifier_engine import reading
from tests.test_graph_completion_numeric import artificial
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B
from tests.test_rivals_grammar import problem


def control(names=("left", "right", "amplitude", "shift")):
    a, b, x, y = names
    flags = [
        {"kind": "path", "source": first, "target": last}
        for first, last in ((a, x), (b, y), (x, y))
    ]
    spec = problem([a, b], [x, y], flags)
    task = spec.model_copy(
        update={
            "channels": [
                c.model_copy(update={"domain": "nonnegative"})
                if c.role == "targets"
                else c
                for c in spec.channels
            ]
        }
    )
    t = np.linspace(0, 5, 21)
    rows = []
    for i in range(6):
        u = (1 + i // 2) * 0.25 + 0.2 * np.sin(t)
        v = (0.5 - 0.2 * (i % 2)) * np.cos(t)
        response = np.empty_like(t)
        shift = np.empty_like(t)
        response[0] = 0.5 + i // 2 * 0.04
        shift[0] = 0.12
        for j, step in enumerate(np.diff(t)):
            push = 0.05 * u[j] ** 2
            a0 = response[j]
            response[j + 1] = a0 + step * (push - (0.03 + 0.04 * v[j]) * a0)
            shift[j + 1] = shift[j] + step * (0.08 * a0 * v[j] ** 2 - 0.02 * shift[j])
        rows.append(
            {
                "time": t.tolist(),
                "trajectory_id": "train_" + str(70 - i),
                "targets": {x: response.tolist(), y: shift.tolist()},
                "inputs": {a: u.tolist(), b: v.tolist()},
                "auxiliaries": {},
                "covariates": {},
            }
        )
    data = Training.prepare(replace(B, task=task), rows)
    observation = law() | {"post_start_errors": "none", "target_sd": {x: 0.0, y: 0.0}}
    ctx = engine.context(data, reading("path"), observation)
    return Problem(data, ctx, (), {})


def test_measurement_projections_have_no_inferred_nonnegative_driver():
    p = control()
    t = p.data
    counter = Counter()
    offers = list(measured.candidates(p, counter))
    assert offers and counter["linear_solves"] > 0
    assert all(a.valid(t) for a in offers[:12])
    with pytest.raises(ValueError):
        measured.pool(t, "y1", "unregistered")
    with pytest.raises(ValueError, match="path review"):
        next(measured.candidates(artificial()[0], Counter()))


def test_renamed_control_reproduces_menu_without_hidden_observation():
    def entries(p):
        t = p.data
        v = graph.Flow
        g = models.Observed(
            (), (v(("+y1",), "level", ("u1",)), v(("+y2",), "level", ("y1", "u2")))
        )
        bank, description = menu.build(p, Intervals(t), g, [])
        assert set(bank) == set(edits.LIMITS) and 0 < len(bank["measured"]) <= 12
        assert all(
            len(q.offer.seed.model["flows"]) <= graph.MAX_FLOWS
            for q in bank["measured"]
        )
        return description

    assert entries(control()) == entries(
        control(("burnish", "context", "alpha", "pool"))
    )


def test_original_deployment_veto_does_not_remove_starting_point():
    p, g, q = artificial()
    h = replace(g, flows=(*g.flows, fixed.process("z1", ("u2",))))
    prior = q | {
        "model": fixed.plain(h),
        "slot": "begin",
        "source": "polynomial",
        "admissible": False,
        "reasons": ["companion_regression"],
        "result": q["result"] | {"theta": [*q["result"]["theta"][:-1], 0.05, -0.1]},
    }
    bank, info = menu.build(p, Intervals(p.data), g, [prior, prior])
    assert len(bank["fixed"]) == 1 and bank["bend"] and bank["exchange"]
    assert info["screen"]["duplicate_seed"] >= 1 and not bank["measured"]
