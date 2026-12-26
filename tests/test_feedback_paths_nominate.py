"""Matched candidate lists, arbitrary channel names and bad invitations."""

from copy import deepcopy

import pytest

from scripts.feedback_paths import nominate
from scripts.feedback_paths.integrate import Data
from scripts.feedback_paths.public import Brief
from scripts.feedback_paths.questions import SKETCHES
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator
from tests.test_feedback_paths_graph import process
from tests.test_rivals_grammar import problem
from tests.test_rivals_routes import data


def pair(a, b, x, y):
    clauses = [
        {"source": a, "target": x, "kind": "memory"},
        {"source": b, "target": y, "kind": "memory"},
        {"source": x, "target": y, "kind": "path"},
        {"source": y, "target": x, "kind": "path"},
    ]
    task = problem([a, b], [x, y], clauses)
    return Brief("Outputs respond to both commands", task)


def test_rhs_control_and_renamed_dual_output_tasks():
    left = pair("ax", "ay", "east", "north")
    right = pair("j", "r", "v", "d")
    result = []
    for b in (left, right):
        x = Data.prepare(b, data(b.task))
        _, jobs, which = nominate.deterministic(b, x, None)
        result.append(jobs)
        assert len(jobs) == 32 and len(which["F"]) == len(which["D"]) == 20
        assert which["F"][:8] == which["D"][:8]
        assert all(not jobs[k].model.coupled for k in which["F"])
        assert all(jobs[k].model.coupled for k in which["D"][8:])
        assert all(len(p.model.flows) <= 12 for p in jobs.values())
        assert all({("y1", "y2"), ("y2", "y1")} <= p.model.edges for p in jobs.values())
    assert result[0] == result[1]


def test_bad_sketch_keeps_corresponding_control():
    a = brief()
    x = Data.prepare(a, oscillator()[0])
    _, jobs, which = nominate.deterministic(a, x, x.reference)
    records = [
        {
            "seed": seed,
            "status": "parsed",
            "request": "a",
            "answer": {
                "hidden": [{"initial": "zero"}],
                "processes": [process("z1", "u1"), process("y1", "z1")],
            },
        }
        for seed in SKETCHES
    ]
    records = deepcopy(records)
    records[2]["status"] = "unfinished"
    records[3]["answer"]["processes"] = [process("y1", "u1")]
    extra, chosen, decisions = nominate.hybrid(a, jobs, which, records)
    assert [v["status"] for v in decisions] == [
        "invited",
        "duplicate",
        "unfinished",
        "rejected",
    ]
    assert len(extra) == 2 and chosen[14:] == which["D"][14:]
    assert chosen[:12] == which["D"][:12]
    assert chosen[12:14] == list(extra)
    with pytest.raises(ValueError, match="Incomplete"):
        nominate.hybrid(a, jobs, which, records[:-1])
    with pytest.raises(ValueError, match="Unknown motif"):
        nominate.construct(a, [], "irregular")
