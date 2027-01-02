from dataclasses import replace
from math import nextafter

from scripts.feedback_paths.graph import Flow, Model
from scripts.graph_completion.offers import process as term
from scripts.guarded_completion import certificate as c
from tests.test_graph_completion_numeric import artificial


def test_zero_diagonal_off_diagonal_is_not_negligible():
    # Three positive observations could mask a negative interval near zero.
    g = Model(("signed",), (term("y1", ("z1", "z1")), term("y1", ("z1",))))
    assert c.face(g, [2, 0], "y1")["verified"]
    assert not c.face(g, [2, -1e-300], "y1")["verified"]
    h = replace(g, flows=(*g.flows, term("y1", ())))
    assert c.face(h, [1, -2, 1], "y1")["verified"]
    assert not c.face(h, [1, -nextafter(2, 3), 1], "y1")["verified"]


def test_shared_flow_opposite_sign_and_state_shift():
    g = Model(
        ("stock",),
        (Flow(("-y1", "+z1"), "level", ("u1", "u1")), term("y1", ("y1", "z1"))),
    )
    assert not c.face(g, [1, -100], "y1")["verified"]
    assert c.face(g, [1, -100], "z1")["verified"]
    assert c.linear_blocks(g)
    h = replace(g, flows=(*g.flows, term("z1", ("y1",))))
    assert not c.linear_blocks(h)
    j = replace(g, flows=(term("y1", ("u1", "z1", "u1")),))
    assert not c.face(j, [1], "y1")["verified"]


def test_triangular_blocks_are_finite_but_self_square_is_unresolved():
    p, g, point = artificial()
    assert not c.assess(p.data, point | {"readout": None})["verified"]
    cert = c.assess(p.data, point)
    assert cert["verified"] and cert["finite_horizons"]
    assert not c.assess(p.data, point | {"addition": {"term": "unsupported"}})[
        "verified"
    ]
    nonlinear = replace(g, flows=(*g.flows, term("y1", ("y1", "y1"))))
    assert c.face(nonlinear, [*point["result"]["theta"][:-1], 100], "y1")["verified"]
    assert not c.linear_blocks(nonlinear)
    h = replace(g, hidden=("stock",))
    assert c.states(p.data, h) == ("y1", "z1")
