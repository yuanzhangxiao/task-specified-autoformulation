"""Test generic path ordering, feedback and coordinate symmetry on small graphs."""

import numpy as np
import pytest

from scripts.feedback_paths.audit import Profile
from scripts.independent_verifier import curves, witness


def profile(*edges):
    live = {(s, t): sign for s, t, sign in edges if sign != "inactive"}
    return Profile(("z1",), {(s, t) for s, t, _ in edges}, live, None, [])


def test_two_paths_can_still_visit_the_target_too_early():
    p = profile(("u", "y", "+"), ("y", "a", "+"), ("a", "y", "-"))
    r = witness.chain(p, ["u", "a", "y"], [None, None])
    assert r == {"status": "conflict", "reason": "no_shared_path"}
    loop = witness.chain(p, ["y", "a", "y"], [None, "-"])
    assert loop["status"] == "consistent"
    assert witness.chain(p, ["y", "a", "y"], [None, "+"])["status"] == "conflict"


def test_unknown_sign_activity_and_order_are_different():
    p = profile(("u", "a", "-"), ("a", "w", "-"), ("w", "b", "mixed"), ("b", "y", "+"))
    nodes = ["u", "w", "b", "y"]
    assert witness.chain(p, nodes, ["+", None, "+"])["status"] == "consistent"
    assert witness.chain(p, nodes, ["+", "+", "+"])["status"] == "unresolved"
    assert witness.chain(p, nodes, ["-", None, None])["status"] == "conflict"
    assert witness.chain(p, ["u", "b", "w", "y"], [None] * 3)["status"] == "conflict"
    with pytest.raises(ValueError):
        witness.chain(p, nodes, ["-"])
    p = profile(("v", "a", "inactive"), ("a", "t", "+"))
    assert witness.chain(p, ["v", "a", "t"], [None, None])["status"] == "unresolved"


def test_unknown_orientation_is_not_an_extra_confirmed_inhibitor():
    role = "inhibitory_return"
    c = {"y1/y1/" + role: {"scope": "unobserved"}}
    ctx = {"bullets": {"L2": {"atoms": c, "chain_status": "inapplicable"}}}
    item = {
        "kind": role,
        "source": "y1",
        "target": "y1",
        "status": "consistent",
        "citation": "L2",
    }
    row = {
        "graph": {
            "active": [["y1", "z1", "+"], ["z1", "y1", "-"]],
            "latent": ["z1"],
            "edges": [["y1", "z1"], ["z1", "y1"]],
        },
        "cases": {"effects": {"checks": [{}, item]}},
        "signed": ["z1"],
    }
    flags = witness.role_audit(row, ctx)["scope_flags"]
    assert flags[0]["alternatives"] == ["conflict", "consistent"]
    assert not witness.role_audit(row | {"signed": []}, ctx)["scope_flags"]


def test_array_resume_cannot_replace_predictions(tmp_path):
    a = np.arange(6, dtype=float).reshape(2, 1, 3)
    p = tmp_path / "predictions.npy"
    curves.save(p, a)
    curves.save(p, a)
    assert np.array_equal(np.load(p, allow_pickle=False), a)
    with pytest.raises(ValueError):
        curves.save(p, a + 1)
