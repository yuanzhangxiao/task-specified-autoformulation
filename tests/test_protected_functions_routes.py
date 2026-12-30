"""A causal input, an unrelated input and two simultaneous signed state equations."""

from dataclasses import asdict, replace

import numpy as np
import pytest
from scipy.signal import lsim

from scripts.feedback_paths import graph, integrate
from scripts.flow_verifier import engine
from scripts.function_revision import audit, trials
from scripts.independent_verifier.training import Training
from scripts.joint_fitting import recovery
from scripts.model_discovery.inputs import Problem
from scripts.protected_functions import opportunity, routes
from tests.test_feedback_paths_fit import oscillator
from tests.test_flow_verifier_engine import reading
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B


def matched_problem():
    rows = []
    clock = np.linspace(0, 60, 81)
    for i in range(6):
        drive = np.sin((0.3 + 0.05 * (i // 2)) * clock)
        load = (-1) ** i * np.cos(0.18 * clock)
        system = ([[-0.4, -0.5], [0.25, -0.2]], [[0.2], [0.0]], [[1.0, 0.0]], [[0.0]])
        _, out, _ = lsim(system, drive + 0.6 * load, clock)
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": clock.tolist(),
                "inputs": {"drive": drive.tolist()},
                "targets": {"position": out.tolist()},
                "auxiliaries": {"load": load.tolist()},
                "covariates": {},
            }
        )
    t = Training.prepare(B, rows)
    c = engine.context(
        t,
        reading("path"),
        law() | {"post_start_errors": "none", "target_sd": {"position": 0.0}},
    )
    _, m = oscillator()
    base = integrate.Field.build(B, m)
    unit = t.data.info["scale"]
    start = np.array([0.2 * unit["drive"] / unit["position"], 0.4, -0.5, 0.25, 0.2])
    result = recovery.assess(B, t.data, base, start)
    rev = audit.assess(t, c, asdict(m), None, result)
    problem = Problem(t, c, (), {})
    parent = trials.parent(
        problem,
        {
            "fit": {"option": {"model": asdict(m)}, "result": result},
            "assessment": rev,
            "endorsed": bool(c.program.covered and rev["grade"] == "supported"),
        },
    )
    record = {
        "original": parent,
        "slots": [],
        "incumbent": "original",
        "gate": {"ask": False, "reason": "unresolved_optimization"},
    }
    return (
        problem,
        opportunity.review(problem, record | {"selected": parent}, record),
        parent,
    )


def test_graph_repair_matches_count_and_removal_is_a_real_replay(tmp_path):
    problem, where, winner = matched_problem()
    assert where.details["scope"] == "closed"
    assert where.details["diagnostic"] == "missing_route"
    assert where.details["bound"]["bound"] == pytest.approx(
        winner["result"]["loss"], rel=1e-6
    )
    work = routes.paired(trials.Ledger(problem, tmp_path, "test", False), where, winner)
    assert len(work["restart"]) == len(work["graph"]) == 3
    assert all(v["work"]["calls"] <= 108 for group in work.values() for v in group)
    top = trials.best(winner, work["graph"])
    assert top["source"] == "graph" and top["admissible"]
    assert top["initial"]["factors"] == ["u2"]
    assert top["result"]["loss"] < 1e-6
    assert top["deletion"]["change"] > 0.1 and top["deletion"]["active"]
    assert all(
        v["result"] is None or v["result"]["loss"] > 0.1 for v in work["restart"]
    )
    assert work == routes.paired(
        trials.Ledger(problem, tmp_path, "test", True), where, winner
    )
    forbidden = replace(
        where,
        details=where.details
        | {"bound": {"witnesses": [{"source": "u1", "target": "y1"}]}},
    )
    with pytest.raises(ValueError, match="ancestor"):
        routes.shortlist(problem.data, forbidden)


def test_ejection_preserves_width_and_hidden_start_positions():
    _, base = oscillator()
    f = list(base.flows)
    for i in (0, 3):
        f[i] = replace(f[i], shape="sat")
    model = graph.Model(("signed",), tuple(f))
    b = integrate.Field.build(B, model)
    assert routes._marks(b, list(range(b.count)), 0) == [1, 2, 3, 4, 0.0, 6, 7]
    assert routes._marks(b, list(range(b.count)), 1) == [0, 2, 3, 4, 0.0, 5, 6, 7]
