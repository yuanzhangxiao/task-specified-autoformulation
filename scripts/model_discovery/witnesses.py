"""Enumerate the possible participants of one verified formal finding.

The admission verifier answers an existential question. Its first successful
path is enough to accept a claim and generally insufficient to identify a state.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

from scripts.feedback_paths import graph
from scripts.flow_verifier import actors, domains, language, process, transfers, verify


def established(finding: dict) -> bool:
    return finding["status"] == "consistent" and finding["role"] == "required"


def restrict(finding: dict, names) -> list[str]:
    requested = finding.get("actor", "internal")
    return sorted(set(names) if requested == "internal" else set(names) & {requested})


def recorded(finding: dict) -> list[str]:
    """Participants recorded in a receipt alone, respecting any named subject."""
    if not established(finding):
        return []
    e = finding.get("evidence", {})
    if finding["kind"] == "opposing_recovery":
        refined = [v["actor"] for v in finding.get("refinement", []) if v["pass"]]
        return restrict(finding, [*e.get("actors", []), *refined])
    if finding["kind"] == "exclusive_production":
        paths = [
            v["path"][:-1]
            for row in e.get("entries", [])
            for v in row.get("routes", [])
        ]
        return restrict(finding, set.intersection(*map(set, paths))) if paths else []
    who = e.get("witness", {}).get("actor", e.get("actor"))
    return restrict(finding, [who]) if who else []


def routes(
    r: actors.Realization, q: language.Claim, checked: verify.Fit | None
) -> list[dict]:
    """Recheck signs and joint activity on every simple route and participant.

    Restrict the graph view to a single path, retaining *full model* derivatives
    and exactly the original transmission control on the complete fitted system.
    """
    options = []
    for path in graph.paths(r.profile.declared, q.source, q.target):
        edges = set(pairwise(path))
        profile = replace(
            r.profile,
            declared=edges,
            active={e: v for e, v in r.profile.active.items() if e in edges},
        )
        single = replace(r, profile=profile, model=None, gains=())
        for name in sorted(set(r.participants(q)) & set(path[1:-1])):
            claim = replace(q, actor=name)
            if checked is not None:
                result = verify.relay(replace(checked, r=single), claim)
            else:
                result = actors.via(single, claim)
            if result["status"] == "consistent":
                witness = result["witness"]
                if (witness["actor"], witness["path"]) != (name, list(path)):
                    raise ValueError("Witness outside the tested path")
                options.append(
                    witness | {"transmission": result.get("transmission_check")}
                )
    return options


def collect(
    r: actors.Realization, finding: dict, checked: verify.Fit | None = None
) -> list[dict]:
    """All possible bindings before using any measurements of an internal state."""
    if not established(finding):
        return []
    if checked is not None and checked.r is not r:
        raise ValueError("Incompatible transmission checks")
    kind = finding["kind"]
    if kind not in language.PROPERTIES or kind in language.PRIMITIVES:
        return []
    if kind == "opposing_recovery" or "source" not in finding:
        return [
            finding.get("evidence", {}).get("witness", {}) | {"actor": a}
            for a in recorded(finding)
        ]
    q = language.Claim(
        **{k: finding[k] for k in ("kind", "source", "target", "actor", "role")}
    )
    if kind in language.CHAINS:
        return routes(r, q, checked)
    results = []
    for a in r.participants(q):
        named = replace(q, actor=a)
        if kind == "common_loss":
            row = process.common_loss(r, named)
        elif kind == "accumulated_opposition":
            row = actors.opposition(r, named)
        elif kind == "exclusive_production":
            # Check the named universal cut, including inactive possible bypasses.
            row = transfers.exclusive(
                domains.for_transfer(r, domains.certified(r)), named
            )
        else:
            continue
        if row["status"] == "consistent":
            results.append({"actor": a, "basis": row["basis"]})
    return results
