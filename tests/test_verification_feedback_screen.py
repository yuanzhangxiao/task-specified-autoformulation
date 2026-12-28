"""Role constraints and mechanism screening cannot use an anticipated fit result."""

from dataclasses import replace

from scripts.feedback_paths.graph import Model
from scripts.flow_verifier.language import Claim
from scripts.joint_construction.bounds import Observations
from scripts.joint_construction.compose import term
from scripts.verification_feedback import screen
from tests.test_verification_feedback_edits import original

OBS = Observations(frozenset({"u1", "y1"}), (), {}, True)


def test_bypass_clearance_and_declarations_are_distinct():
    f = term("-z1", "u1", "z1", also="+z2")
    out = term("-z2", "z2", also="+y1")
    q = Claim("exclusive_production", "u1", "y1", "internal")
    m = Model(("stock", "stock"), (f, out, term("-y1", "u1", "y1")))
    assert screen.possible(m, q, OBS)
    m2 = replace(m, flows=(*m.flows, term("-z1", "u1", "z1", also="+y1")))
    assert not screen.possible(m2, q, OBS)
    assert screen.distances(m, m2)["added"] == 1


def test_integrator_requires_a_common_participant_and_orientation():
    m = original()
    q = Claim("accumulated_opposition", "u1", "y1", "internal")
    assert not screen.possible(m, q, OBS)
    reduced = replace(
        m, flows=(term("-y1", "z1"), term("+z1", "y1"), term("+y1", "u1"))
    )
    assert screen.possible(reduced, q, OBS)
    assert not screen.possible(reduced, replace(q, actor="y2"), OBS)
    remove = Claim("removal_via", "y1", "y1", "internal")
    assert not screen.possible(reduced, remove, OBS)
    assert screen.possible(replace(reduced, hidden=("stock",)), remove, OBS)
    assert not screen.possible(m, Claim("path", "u1", "y1", "none", "forbidden"), OBS)
