"""A graph witness binds the entire route in one context."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths.audit import Profile
from scripts.feedback_paths.graph import Flow, Model
from scripts.flow_verifier import actors
from scripts.flow_verifier.language import Claim
from scripts.flow_verifier.process import common_loss, exclusive


def flow(factors, *effects):
    return Flow(effects, "level", tuple(factors.split()))


def realization(*flows, signs=None, hidden=("stock",), outputs=("y1",), gains=None):
    model = Model(hidden, flows)
    points = {s: np.array([0.5, 1.0]) for s in (*outputs, *model.z, "u1")}
    edges = {(a, b[1:]): b[0] for f in flows for a in f.factors for b in f.effects}
    active = edges if signs is None else signs
    profile = Profile(model.z, model.edges, active, None, [])
    slopes = {e: np.array([1.0, 1.0]) for e in model.edges}
    free = {k for k, start in zip(model.z, hidden, strict=True) if start != "stock"}
    return actors.Realization(
        profile,
        outputs,
        model,
        gains or (1.0,) * len(flows),
        frozenset(points.keys() - free),
        actors.Activity(points, slopes),
    )


def test_one_actor_per_path_and_endpoint_first():
    q = Claim("route_via", "u1", "y1", "y2")
    entered = realization(
        flow("u1", "+y1"),
        flow("y1", "+y2"),
        flow("y2", "+y1"),
        flow("u1", "+z1"),
        flow("z1", "+y1"),
        outputs=("y1", "y2"),
    )
    assert actors.via(entered, q)["status"] == "conflict"
    assert actors.via(entered, replace(q, actor="internal"))["status"] == "consistent"
    assert actors.via(replace(entered, endpoint="level"), q)["status"] == "unresolved"


@pytest.mark.parametrize(
    "a,b,kind,expected",
    [
        ("+", "+", "stock", "consistent"),
        ("-", "-", "stock", "conflict"),
        ("+", "-", "stock", "conflict"),
        ("-", "+", "signed", "conflict"),
        ("+", "+", "signed", "unresolved"),
        ("-", "-", "signed", "unresolved"),
        ("+", "+", "zero", "unresolved"),
    ],
)
def test_gain_leg_polarity(a, b, kind, expected):
    q = Claim("gain_via", "u1", "y1", "internal")
    r = realization(flow("u1", a + "z1"), flow("z1", b + "y1"), hidden=(kind,))
    assert actors.via(r, q)["status"] == expected
    assert actors.via(r, replace(q, kind="route_via"))["status"] == "consistent"


def test_unrelated_contexts_cannot_support_a_join():
    q = Claim("gain_via", "u1", "y1", "internal")
    r = realization(flow("u1", "+z1"), flow("z1", "+y1"))
    r.activity.slopes.update(
        {("u1", "z1"): np.array([1, 0]), ("z1", "y1"): np.array([0, 1])}
    )
    assert actors.via(r, q)["status"] == "unresolved"
    assert actors.via(replace(r, activity=None), q)["status"] == "unresolved"


def test_same_integrator_not_net_feedback_of_other_actor():
    q = Claim("accumulated_opposition", "u1", "y1", "internal")
    loop = [
        flow("u1", "+y1"),
        flow("y1", "+z1"),
        flow("y1", "+z2"),
        flow("z2", "-z2"),
        flow("z2", "-y1"),
    ]
    r = realization(*loop, flow("z1", "+y1"), hidden=("signed", "stock"))
    assert actors.opposition(r, q)["status"] == "unresolved"
    r = realization(*loop, flow("z1", "-y1"), hidden=("signed", "stock"))
    assert actors.opposition(r, q)["status"] == "consistent"


def test_two_separate_removals_are_not_one_process():
    q = Claim("common_loss", "y1", "y1", "y2")
    features = "y1 y2"
    r = realization(flow(features, "-y1", "-y2"), outputs=("y1", "y2"))
    assert common_loss(r, q)["status"] == "consistent"
    r = realization(flow(features, "-y1"), flow(features, "-y2"), outputs=("y1", "y2"))
    assert common_loss(r, q)["status"] == "unresolved"
    r = realization(flow("y1 z1", "-y1", "-z1"), outputs=("y1", "y2"))
    assert common_loss(r, q)["status"] == "conflict"


def test_sign_certificate_includes_longer_walks_and_both_driver_signs():
    q = Claim("accumulated_opposition", "u1", "y1", "internal")
    r = realization(
        flow("u1", "-y1"),
        flow("y1", "-z1"),
        flow("z1", "-z2"),
        flow("z2", "+y1"),
        flow("z1", "-z1"),
        hidden=("signed", "signed"),
    )
    proof = actors.opposition(r, q)
    assert proof["status"] == "conflict" and proof["orientation"]["z2"] == -1
    different = realization(*r.model.flows, flow("z1", "+y1"), hidden=r.model.hidden)
    assert actors.cooperative(different, "u1", "y1") is None
    nonlinear = realization(*r.model.flows, flow("y1 z1", "+y1"), hidden=r.model.hidden)
    assert actors.cooperative(nonlinear, "u1", "y1") is None


def test_unconnected_stock_and_explicit_rate_with_no_variation():
    q = Claim("common_loss", "y1", "y1", "internal")
    r = realization(flow("y1", "-y1"), flow("z1", "-z1"))
    assert common_loss(r, q)["status"] == "conflict"
    r = realization(flow("y1 z1", "-y1", "-z1"))
    r.activity.points["z1"][:] = 1.0
    assert common_loss(r, q)["status"] == "unresolved"


def test_scoped_all_entries_exclusion_is_not_driver_exclusion():
    q = Claim("exclusive_production", "u1", "y1", "internal")
    f = "u1 z1"
    via = [flow(f, "-z1", "+z2"), flow("z2", "-z2", "+y1")]
    direct = flow(f, "-z1", "+y1")
    clearance = flow("u1 y1", "-y1")

    def result(*fl):
        return exclusive(realization(*fl, hidden=("stock", "stock")), q)["status"]

    assert result(*via) == result(*via, clearance) == "consistent"
    assert result(*via, direct) == result(direct) == "conflict"
    assert result(clearance) == "unresolved"
    assert result(*via, flow(f, "+y1")) == "unresolved"
    assert result(*via, flow("u1 u1 z1", "-z1", "+y1")) == "unresolved"
    assert result(flow(f, "-z1", "+z2")) == "unresolved"
    rev = realization(flow(f, "+z1", "-y1"), gains=(-1.0,))
    assert exclusive(rev, q)["status"] == "conflict"


def test_role_of_stage_can_be_declared():
    q = Claim("exclusive_production", "u1", "y1", "y2")
    r = realization(
        flow("u1 z1", "-z1", "+z2"),
        flow("z2", "+y2"),
        flow("y2", "+y1"),
        hidden=("stock", "stock"),
        outputs=("y1", "y2"),
    )
    assert exclusive(r, q)["status"] == "consistent"
    split = realization(
        *r.model.flows, flow("z2", "+y1"), hidden=r.model.hidden, outputs=r.outputs
    )
    assert exclusive(split, q)["status"] == "conflict"
