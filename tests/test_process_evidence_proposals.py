"""Mechanism invitations share starts and cannot use forecast outcomes."""

from dataclasses import asdict

import numpy as np

from scripts.feedback_paths import graph, integrate
from scripts.process_evidence import proposals
from tests.test_process_evidence_coordinates import varying
from tests.test_process_evidence_interpret import claim


def seed():
    m = graph.Model(
        ("signed",),
        (
            graph.Flow(("+y1",), "level", ("u1",)),
            graph.Flow(("-y1",), "sin", ("z1",)),
            graph.Flow(("-y1",), "level", ("y1",)),
            graph.Flow(("-z1",), "level", ("u1",)),
            graph.Flow(("+z1",), "level", ("y1",)),
            graph.Flow(("-z1",), "level", ("z1",)),
        ),
    )
    return m, [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]


def test_physical_coefficients_are_not_shifted_by_removing_a_term():
    b, _, _ = varying()
    m, p = seed()
    (pure, w), (driven, a) = proposals.simplify(b, m, p, "y1", False)
    assert (
        pure.key != m.key
        and driven.key != pure.key
        and ("u1", "z1") not in pure.edges
        and ("z1", "z1") not in driven.edges
    )
    assert w == [0.2, 0.4, 0.6, 1.0, 1.4, 1.6] and a == [
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
        1.4,
        1.6,
    ]
    assert len(a) == integrate.Field.build(b, driven).count


def test_matched_slots_and_restrictions():
    b, rows, d = varying()
    m, p = seed()
    old = {
        "point": {
            "result": {"issues": [], "loss": 1.0, "theta": p},
            "option": {"model": asdict(m)},
        }
    }
    assert not proposals.nominate_all(b, d, rows, old, {"triggers": []})[0]
    for prop, s in (
        ("shared_loss", "y1"),
        ("accumulation", "y1"),
        ("adaptation", "u1"),
    ):
        scope = {
            "strict": [claim(prop, s)],
            "process": [claim(prop, s)],
            "triggers": [prop],
        }
        opts, steps = proposals.nominate_all(b, d, rows, old, scope)
        assert steps["structures"] == 1 and len(opts) == 4
        assert {v["start"] for v in opts.values()} == {0, 1}
        assert opts["refit-00-0"]["key"] == m.key != opts["extend-00-0"]["key"]
        assert np.isfinite(opts["extend-00-0"]["screen"])
        if prop == "adaptation":
            assert "readout" in opts["extend-00-0"]
