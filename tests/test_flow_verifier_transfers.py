"""The reachability of an output by two inhibitions cannot prove production."""

from dataclasses import replace

from scripts.flow_verifier import actors, controls, transfers
from scripts.flow_verifier.language import Claim

Q = Claim("exclusive_production", "u1", "y1", "internal")


def evaluate(*terms, q=Q):
    test = {
        "inputs": ["u1"],
        "targets": ["y1", "y2", "y3"],
        "hidden": ["stock", "stock"],
        "claim": vars(q),
        "flows": [
            {"effects": list(signs), "factors": args.split(), "gain": 1.0}
            for args, *signs in terms
        ],
    }
    f, c = controls.polynomial(test)
    return transfers.exclusive(f, c)


STEP = ("u1 z1", "-z1", "+z2")
VIA = (("z2", "-z2", "+y2"), ("y2", "-y2", "+y1"))
SINK = (("z2 y3", "-y3"), ("y1 y3", "-y1"))


def test_genuine_entries_and_clearance_use_distinct_route_types():
    assert evaluate(STEP, *SINK)["status"] == "unresolved"
    claim = replace(Q, actor="y2")
    out = evaluate(STEP, *VIA, *SINK, q=claim)
    assert out["status"] == "consistent"
    assert out["entries"][0]["routes"][0]["processes"] == [0, 1, 2]
    assert evaluate(STEP, *VIA, ("z2", "-z2", "+y1"), q=claim)["status"] == "conflict"
    assert evaluate(STEP, *VIA, ("z2", "+y1"), q=claim)["status"] == "unresolved"


def test_entries_from_multiple_stocks_cannot_hide_bypass():
    assert evaluate(STEP, *VIA, ("u1 y3", "-y3", "+y1"))["status"] == "conflict"
    assert (
        evaluate(STEP, *VIA, ("u1 y3", "-y3"), ("u1 y3", "+y1"))["status"]
        == "unresolved"
    )
    assert evaluate(STEP, *VIA, ("u1 y3", "+y1"))["status"] == "unresolved"
    assert evaluate(STEP, *VIA, ("u1 y1", "-y1"))["status"] == "consistent"
    assert evaluate(STEP, *VIA, ("u1", "+y1"))["status"] == "consistent"


def test_no_confirmation_from_cancelled_motion():
    out = evaluate(STEP, *VIA, ("z1 u1", "+z1"), ("u1 z1", "-z2"))
    assert out["status"] == "unresolved"
    out = evaluate(STEP, *VIA, ("y2", "-y1"))
    assert out["status"] == "unresolved"


def test_simple_path_missing_when_feedback_revisits_an_upstream_vertex():
    q = Claim("route_via", "u1", "y1", "y2")
    m, _ = controls.polynomial(
        {
            "inputs": ["u1"],
            "targets": ["y1", "y2"],
            "hidden": ["stock"],
            "claim": vars(q),
            "flows": [
                {"effects": [end], "factors": factors.split(), "gain": 1.0}
                for factors, end in [
                    ("u1", "+z1"),
                    ("z1", "+y2"),
                    ("y2 z1", "-z1"),
                    ("z1", "+y1"),
                ]
            ],
        }
    )
    row = transfers.feedback(m, q, actors.via(m, q))
    assert row["basis"] == "feedback_before_target"
    assert row["status"] == "unresolved"
