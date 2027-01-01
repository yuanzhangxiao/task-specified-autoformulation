"""Structural scope checks shared by early and late ODE nominations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from scripts.feedback_paths import graph
from scripts.integration_audit.training import cone, edges

from .evidence import Evidence


@dataclass(frozen=True, order=True)
class Port:
    source: str
    carrier: str
    receiver: str
    target: str


def bridge(connections, states, source, target):
    """Enumerate every one-edge bridge, including states in feedback loops."""
    suffix = cone(connections, target)
    if source in suffix:
        return []
    upstream = cone({(b, a) for a, b in connections}, source)
    return [
        Port(source, a, b, target)
        for a, b in product((source, *states), states)
        if a in upstream and b in suffix
    ]


def opportunities(ev: Evidence, model: graph.Model) -> list[Port]:
    """Do not enforce a single member of an indistinguishable set."""
    if ev.errors or ev.impossible:
        return []
    states = (*ev.t.brief.y, *model.z)
    pairs = ev.missing(model.edges)
    needed = {
        (s, p.target)
        for p in pairs
        if p.sources in ev.groups[p.target]
        for s in p.sources
    }
    return [q for s, t in sorted(needed) for q in bridge(model.edges, states, s, t)]


def forbidden(problem, connections) -> list[str]:
    """Only an explicit all-route exclusion prohibits the whole driver.

    In particular a forbidden sign, a process-specific claim or the mere word
    "optional" is not such a restriction.
    """
    return [
        citation
        for citation, q in problem.context.program.binding
        if q.role == "forbidden"
        and q.kind == "path"
        and graph.paths(connections, q.source, q.target)
    ]


def _route(claim, connections):
    paths = graph.paths(connections, claim.source, claim.target)
    if claim.kind in {"path", "negative_path"}:
        return bool(paths)
    if claim.kind in {"route_via", "gain_via", "removal_via"}:
        return any(
            len(v) > 2 and (claim.actor == "internal" or claim.actor in v[1:-1])
            for v in paths
        )
    return False


def veto(problem, ev: Evidence, old: set, child: set) -> str | None:
    """Check bans, existing route requirements and every earlier distinction."""
    if forbidden(problem, child):
        return "forbidden_path"
    for _, q in problem.context.program.binding:
        if q.role == "required" and _route(q, old) and not _route(q, child):
            return "lost_required_route"
    if ev.lost(old, child):
        return "lost_information"
    a, b = ev.disclose(old), ev.disclose(child)
    if ev.errors:
        return "uncertainty_outside_estimator"
    if any(
        b["by_target"][y]["floor"] > r["floor"] + 1e-11
        for y, r in a["by_target"].items()
    ):
        return "increased_structural_floor"
    return None


def eligible(problem, ev: Evidence, parent: dict | None) -> dict:
    """This is a structural invitation, not an assertion of physical identity."""
    note = ev.bound(parent)
    if note["decision"] != "review_structure":
        return {"action": note["decision"], "prior": note}
    g = edges(parent["model"])
    banned = forbidden(problem, g)
    if banned:
        return {"action": "resolve_prior_ban", "citations": banned, "prior": note}
    return {"action": "offer", "prior": note}
