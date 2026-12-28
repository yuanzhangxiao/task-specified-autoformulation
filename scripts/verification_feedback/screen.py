"""Cheap preferences on typed processes. None of these checks certifies a fit."""

from __future__ import annotations

from scripts.feedback_paths import graph
from scripts.feedback_paths.graph import Model
from scripts.flow_verifier import language, process
from scripts.joint_construction import bounds, requirements


def stages(m: Model, q: language.Claim) -> bool:
    """Look for a connected material route. Do not ban the whole input."""
    starts = []
    transfers = set()
    for f in m.flows:
        for sign in (1, -1) if f.free else (1,):
            sinks, sources = process.endpoints(f, sign)
            for a in sinks.intersection(f.factors):
                for b in sources:
                    transfers.add((a, b))
                    if process.scaled(f, q.source, a):
                        starts.append((a, b))
    if not starts:
        return False
    for donor, entry in starts:
        if entry == q.target:
            return False
        tails = graph.paths(transfers, entry, q.target)
        if not any(
            donor not in p and (q.actor == "internal" or q.actor in p) for p in tails
        ):
            return False
    return True


def integrator(m: Model, s: str, t: str, z: str, signs: dict) -> bool:
    affecting = [f for f in m.flows if any(a[1:] == z for a in f.effects)]
    return (
        len(affecting) == 1
        and affecting[0].shape == "level"
        and affecting[0].factors == (t,)
        and (s, t) in signs
        and any(-a in signs.get((z, t), set()) for a in signs.get((t, z), set()))
    )


def possible(m: Model, q: language.Claim, obs: bounds.Observations) -> bool:
    """An inexpensive ranking, including measured participants and compound roles."""
    s, t = q.source, q.target
    paths = graph.paths(m.edges, s, t)
    if q.role == "forbidden":
        return not any(
            q.actor == "none"
            or (len(r) > 2 and (q.actor == "internal" or q.actor in r[1:-1]))
            for r in paths
        )
    safe = bounds.nonnegative(m, obs)
    signs = requirements.possible(m, obs)

    def actor(a):
        return q.actor == "internal" or q.actor == a

    if q.kind == "exclusive_production":
        return stages(m, q)
    if q.kind == "common_loss":
        for f in m.flows:
            for a in f.factors:
                if (
                    a != t
                    and actor(a)
                    and set(f.effects) == {"-" + a, "-" + t}
                    and set(f.factors) <= safe
                    and f.shape != "sin"
                ):
                    return True
        return False
    if q.kind == "accumulated_opposition":
        return any(
            actor(z) and integrator(m, s, t, z, signs)
            for z in {a for _, a in m.edges} - {s, t}
        )
    if q.kind == "opposing_recovery":
        return any(
            actor(a) and graph.paths(m.edges, s, a) and graph.paths(m.edges, a, t)
            for a in {v for _, v in m.edges} - {s, t}
        )
    for p in paths:
        if q.kind == "path":
            return True
        if q.kind in ("negative_path", "weakening") and -1 in requirements.path_signs(
            p, signs
        ):
            return True
        for i, a in enumerate(p[1:-1], 1):
            if not actor(a):
                continue
            if q.kind == "route_via":
                return True
            if a not in safe and a in m.z:
                continue
            first = requirements.path_signs(p[: i + 1], signs)
            last = requirements.path_signs(p[i:], signs)
            if q.kind == "removal_via" and -1 in last:
                return True
            if q.kind == "gain_via" and 1 in first and 1 in last:
                return True
    return False


def distances(before: Model, after: Model) -> dict:
    """Which terms, incidence sets and domains actually changed?"""
    src = {f.canonical({}) for f in before.flows}
    dst = {f.canonical({}) for f in after.flows}
    d = sum(a != b for a, b in zip(before.hidden, after.hidden, strict=False))
    delta = abs(len(before.hidden) - len(after.hidden))
    return {
        "added": len(dst - src),
        "removed": len(src - dst),
        "starts": d,
        "count_change": delta,
        "connections": len(before.edges ^ after.edges),
        "retained": len(src & dst),
        "total": len(src ^ dst) + d + delta,
    }
