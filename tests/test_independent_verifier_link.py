"""Generality and matched-cost boundaries of the supplemental monitor."""

from dataclasses import asdict, replace

import pytest

from scripts.feedback_paths import graph
from scripts.independent_verifier import link, probes, training
from scripts.joint_construction import replay
from tests.test_rivals_grammar import problem


def example():
    task = problem(
        ["actuator"],
        ["left", "right"],
        [{"source": "actuator", "target": "left", "kind": "delayed_path"}],
    )
    brief = training.Brief("opaque", task)
    m = graph.Model(
        ("signed",),
        (
            graph.Flow(("+z1",), "level", ("u1",)),
            graph.Flow(("+y1",), "level", ("z1",)),
        ),
    )
    return brief, probes.attach(m, brief, [{"y": "y2", "u": "u1"}])


def test_cross_effects_do_not_use_names_or_change_the_original_terms():
    b, m = example()
    n = link.augment(b, m)
    assert n.edges - m.edges == {("y2", "y1"), ("y1", "y2")}
    assert n.hidden == m.hidden and n.flows[: len(m.flows)] == m.flows
    assert all(f.free for f in n.flows[len(m.flows) :])
    assert link.augment(b, n) is n and link.augment(replay.rename(b, [])[0], m) == n
    inc = replace(m, flows=m.flows + n.flows[-1:])
    assert link.augment(b, inc).key == n.key


def test_budget_and_receipts(monkeypatch):
    b, m = example()
    opts = {"model": asdict(m), "start": 0, "structure": m.key}
    old = {"unsupported": "cap"}
    assert link.change(b, old) is old
    with pytest.raises(ValueError, match="Wrong"):
        link.change(b, opts | {"structure": "old"})
    assert link.change(b, opts)["structure"] != m.key
    monkeypatch.setattr(graph, "MAX_FLOWS", len(m.flows) + 1)
    assert link.change(b, opts) is opts
