"""Conditional checks cannot infer an interpretation from a mere path."""

from dataclasses import replace

from scripts.feedback_paths.audit import Profile, shared_loss
from scripts.feedback_paths.graph import Flow, Model
from scripts.feedback_paths.public import Brief
from tests.test_feedback_paths_campaign import brief
from tests.test_rivals_grammar import problem


def claim(kind, source="y1", target="y1"):
    return {"kind": kind, "source": source, "target": target}


def test_sign_and_exclusive_mediation_checks():
    active = {
        ("u1", "z1"): "+",
        ("z1", "y1"): "+",
        ("y1", "z1"): "-",
        ("y2", "y1"): "-",
    }
    p = Profile(("z1",), set(active), active, None, [])
    exclusive = claim("exclusive_relay", "u1")
    assert p.test(exclusive)["status"] == "consistent"
    assert p.test(claim("negative_loop"))["status"] == "consistent"
    assert p.test(claim("decreases_rate", "y2"))["status"] == "consistent"
    assert p.test(claim("increases_rate", "y2"))["status"] == "conflict"
    assert p.test(claim("adaptation", "u1"))["status"] == "unresolved"
    alternate = replace(p, declared=set(active) | {("u1", "y2")})
    assert alternate.test(exclusive)["status"] == "unresolved"
    bypass = replace(alternate, active=active | {("u1", "y2"): "+"})
    assert bypass.test(exclusive)["status"] == "conflict"
    assert bypass.test(claim("hidden_relay", "u1"))["status"] == "consistent"
    mixed = replace(p, active=active | {("z1", "y1"): "mixed"})
    assert mixed.test(claim("negative_loop"))["status"] == "unresolved"


def test_true_tie_required_for_explicit_loss_credit():
    m = Model(("stock",), (Flow(("-z1", "-y1"), "level", ("z1", "y1")),))
    active = {("z1", "y1"): "-", ("y1", "z1"): "-"}
    b = brief()
    assert shared_loss(b, m, [1], active) == set()
    task = problem(
        ["drive"], ["out"], [{"kind": "memory", "source": "drive", "target": "out"}]
    )
    ch = task.channels[0].model_copy(update={"domain": "positive"})
    safe = Brief("trial", task.model_copy(update={"channels": [ch, task.channels[1]]}))
    assert shared_loss(safe, m, [1], active) == {"y1"}
    assert not shared_loss(safe, m, [0], active)
    assert not shared_loss(safe, replace(m, hidden=("signed",)), [1], active)
    assert not shared_loss(safe, m, [1], {})
