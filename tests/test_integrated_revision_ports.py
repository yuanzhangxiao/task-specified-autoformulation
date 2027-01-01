"""Cyclic cones, disconnected carriers, forbidden indirect effects and inactivity."""

from dataclasses import replace

from scripts.flow_verifier.language import Claim, Line, Program
from scripts.information_revision import ports
from scripts.information_revision.evidence import Evidence
from scripts.robust_transfer import models
from tests.test_protected_functions_routes import matched_problem


def test_every_one_edge_bridge_through_cycles():
    vertices = ("a", "b", "c", "d", "f", "output")
    connected = {
        ("input", "a"),
        ("a", "b"),
        ("b", "a"),
        ("d", "output"),
        ("output", "f"),
        ("f", "d"),
    }
    options = ports.bridge(connected, vertices, "input", "output")
    assert len(options) == 9
    pairs = {(v.carrier, v.receiver) for v in options}
    assert ("b", "f") in pairs and ("input", "output") in pairs
    for x in ("input", *vertices):
        for y in vertices:
            result = ports.cone(connected | {(x, y)}, "output")
            assert ("input" in result) == ((x, y) in pairs)


def test_permission_is_not_a_ban_and_no_transfer_through_other_targets():
    p, _, parent = matched_problem()
    h = Evidence(p.data)
    model = models.restore(h.t.brief, parent["model"])
    assert ports.eligible(p, h, parent)["action"] == "offer"
    offers = ports.opportunities(h, model)
    assert any(v.source == "u2" and v.receiver == "z1" for v in offers)

    def problem(kind, role):
        claim = Claim(kind, "u2", "y1", "none", role)
        program = Program((Line("L1", (claim,), (), False),))
        return replace(p, context=replace(p.context, program=program))

    graph = model.edges | {("u2", "y2"), ("y2", "z1")}
    assert (
        ports.veto(problem("path", "forbidden"), h, model.edges, graph)
        == "forbidden_path"
    )
    assert (
        ports.veto(problem("negative_path", "forbidden"), h, model.edges, graph) is None
    )
    assert ports.veto(problem("path", "optional"), h, model.edges, graph) is None
    assert ports.veto(p, h, graph, model.edges) == "lost_information"
    assert ports.veto(p, h, graph, set()) == "lost_required_route"
