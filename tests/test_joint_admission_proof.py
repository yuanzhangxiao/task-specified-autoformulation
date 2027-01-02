"""The continuous sign claim must follow from the equation, not a sample."""

from dataclasses import replace
from math import nextafter

import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.graph_completion.offers import plain, process
from scripts.joint_admission import proof
from tests.test_graph_completion_numeric import artificial


def test_nonlinear_face_including_inhibition_shared_flow_and_signed_factor():
    def ok(kind, args, gain=1.0, stocks=("y1",)):
        m = Model(("signed",), (Flow(("+y1",), kind, args, True),))
        return proof.face(m, [gain], set(stocks), "y1")["verified"]

    assert not ok("inhibit", ("y1",), -1)
    assert not ok("inhibit", ("y1", "u1"))
    assert ok("inhibit", ("y1", "u1", "u1"))
    for fn in ("sat", "tanh", "log"):
        assert ok(fn, ("z1", "z1"))
        assert ok(fn, ("y1", "z1"), -4)
        assert not ok(fn, ("z1", "u1"))
        assert not ok(fn, ("z1", "z1"), -1)
    assert not ok("sin", ("z1", "z1"))
    assert not ok("sin", ("z1",), stocks=("y1", "z1"))
    assert not ok("hill", ("u1", "z1"))
    assert ok("hill", ("u1", "z1"), stocks=("y1", "z1"))
    assert ok("level", ("z1",), stocks=("y1", "z1"))
    assert not ok("level", ("z1",))
    m = Model(("stock",), (Flow(("-y1", "+z1"), "inhibit", ("u1",)),))
    assert proof.face(m, [0.5], {"y1", "z1"}, "z1")["verified"]
    assert not proof.face(m, [0.5], {"y1", "z1"}, "y1")["verified"]


def test_stored_precision_combines_polynomial_and_other_terms():
    m = Model(
        ("signed",),
        (
            Flow(("+y1",), "inhibit", ("y1", "u1", "z1")),
            process("y1", ("u1", "u1")),
            process("y1", ("z1", "z1")),
            Flow(("+y1",), "sat", ("u1", "u1")),
        ),
    )

    def check(c):
        return proof.face(m, [c, 1.0, 1.0, 1.0], {"y1"}, "y1")

    assert check(-2.0)["verified"]
    assert not check(nextafter(-2.0, -3.0))["verified"]
    assert check(2.0)["nonnegative"] == [3]
    with pytest.raises(ValueError):
        proof.face(m, [], {"y1"}, "y1")


def test_sign_invariance_does_not_prove_existence_and_feedback_changes_growth():
    m = Model(("signed",), (process("y1", ("y1", "y1")),))

    def grows(g, theta):
        return proof.growth(g, theta, {"y1"})["bounded_on_finite_horizons_in_domain"]

    assert proof.face(m, [1], {"y1"}, "y1")["verified"] and not grows(m, [1])
    assert grows(m, [-1])
    q = replace(m, flows=(process("y1", ("z1", "z1")), process("z1", ("u1",))))
    assert grows(q, [1, 1])
    r = replace(q, flows=(*q.flows, process("z1", ("y1",))))
    assert not grows(r, [1, 1, 1])
    for kind in ("sat", "log"):
        s = replace(r, flows=(Flow(("+y1",), kind, ("z1", "z1")), *r.flows[1:]))
        assert grows(s, [1, 1, 1]) == (kind == "sat")
    assert not grows(Model(("signed",), (process("y1", ("y1", "y1", "u1")),)), [-2])


def test_public_replay_requires_bounds_all_faces_and_domain():
    p, g, point = artificial()
    assert proof.inspect(p.data, point)["verified"]
    for bad in (None, point | {"addition": {}}, point | {"readout": 1}):
        assert not proof.inspect(p.data, bad)["verified"]
    assert not proof.inspect(
        p.data,
        point
        | {
            "model": plain(replace(g, hidden=("stock",))),
            "result": {"theta": [0.15, 0.09, 0.15, -0.12, 0.18, 0.1]},
        },
    )["verified"]
    with pytest.raises(ValueError):
        proof.inspect(p.data, point | {"result": {"theta": [float("nan")]}})
