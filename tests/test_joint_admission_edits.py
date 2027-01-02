from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths import graph
from scripts.graph_completion import offers
from scripts.joint_admission import edits
from scripts.robust_transfer import models
from tests.test_graph_completion_numeric import artificial


def _fixed(t, point):
    return edits.project_fixed(t, point | {"slot": "prior", "source": "square"})


def test_saturating_edits_preserve_initials_and_actual_source():
    problem, _, point = artificial()
    t = problem.data
    start = _fixed(t, point)
    assert start.valid(t)
    previous = point["result"]["theta"]
    bent = list(edits.bends(t, start))
    assert len(bent) > 6
    for choice in bent:
        assert choice.valid(t)
        f, v = choice.image(t)
        assert v[-1] == previous[-1] and len(f.widths) > 0
    z = next(x for x in bent if "inhibit" in x.origin)
    f, v = z.image(t)
    g, w = start.image(t)
    for u in ([1.0, 2.0], [-3.0, -1.0]):
        np.testing.assert_allclose(f.rhs([0.0, 0.0], u, v), g.rhs([0.0, 0.0], u, w))
    with pytest.raises(ValueError, match="polynomial"):
        list(edits.bends(t, z))


def test_remap_gram_when_exchanging_at_capacity():
    p, g, point = artificial()
    t = p.data
    more = [
        ("y1", "u1"),
        ("y1", "u1", "u2"),
        ("y1", "u1", "z1"),
        ("y1", "z1", "z1"),
        ("y1", "u2", "u2"),
        ("y1", "u2", "z1"),
        ("y1", "u1", "u1"),
    ]
    full = replace(
        g, flows=tuple(offers.process("y1", terms) for terms in more) + g.flows
    )
    assert len(full.flows) == graph.MAX_FLOWS
    prior = point | {
        "model": offers.plain(full),
        "result": point["result"] | {"theta": [0.0] * 7 + point["result"]["theta"]},
    }
    start = _fixed(t, prior)
    choices = list(edits.exchanges(t, start))
    assert choices and any(c.valid(t) for c in choices)
    for c in choices:
        m = models.restore(t.brief, c.offer.seed.model)
        assert len(m.flows) == len(full.flows) and m.key != full.key
        assert all(b.terms == (6,) for b in c.blocks)
        assert c.offer.seed.theta[-1] == start.offer.seed.theta[-1]
    assert [q.offer.stamp for q in choices] == [
        q.offer.stamp for q in edits.exchanges(t, start)
    ]


def test_one_open_slot_and_reject_shared_flow_from_bends():
    p, g, point = artificial()
    start = _fixed(p.data, point)
    assert len(list(edits.exchanges(p.data, start))) >= 3
    edit = replace(g, flows=(*g.flows, graph.Flow(("-y1", "+z1"), "level", ("y1",))))
    shared = replace(
        start,
        offer=replace(
            start.offer, seed=replace(start.offer.seed, model=offers.plain(edit))
        ),
    )
    with pytest.raises(ValueError):
        list(edits.bends(p.data, shared))
