"""Production requires transfer into a stock. A decrease in clearance cannot prove it.

This module refines the earlier signed-path experiment without altering its
published receipts. Only a connected sequence of transfers can certify a
material route. Incomplete process declarations can block certification.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from scripts.feedback_paths import graph

from . import process
from .actors import Edge, Realization, verdict
from .language import Claim


@dataclass(frozen=True)
class Leg:
    """One possible movement from a donor to a recipient."""

    index: int
    donor: str
    entry: str
    linked: bool


def network(r: Realization) -> list[Leg]:
    """Keep possible untied production from any stock, including a second donor."""
    if not r.model:
        return []
    states = set(r.outputs) | set(r.profile.latent)
    arcs = []
    for i, (f, g) in enumerate(zip(r.model.flows, r.gains, strict=True)):
        if not g:
            continue
        sinks, sources = process.endpoints(f, g)
        donors = set(f.factors) & states
        for v in sorted(sources):
            # A signed transfer identifies its donor. Other multiplicative
            # factors can regulate the rate without supplying the material.
            linked = sinks & donors
            for a in sorted((linked or donors) - {v}):
                arcs.append(Leg(i, a, v, a in linked))
    return arcs


def active(r: Realization, leg: Leg, driver: str | None) -> np.ndarray | None:
    """Sufficient joint witness after adding all contributions to the derivatives."""
    a, b = leg.donor, leg.entry
    if r.model is None or r.activity is None or not leg.linked:
        return None
    f = r.model.flows[leg.index]
    if not set(f.factors) <= r.safe or not {a, b} <= r.safe or f.shape == "sin":
        return None
    if f.shape == "inhibit" and f.factors[0] == a:
        return None
    if driver and not process.scaled(f, driver, a):
        return None
    edges = {(a, b): 1}
    if driver:
        edges.update({(driver, a): -1, (driver, b): 1})
    if not edges.keys() <= r.profile.active.keys():
        return None
    tests = [r.activity.points[x] > 0 for x in f.factors]
    for e, orientation in edges.items():
        column = r.activity.slopes[e]
        tests.append(
            column * orientation > max(1e-10, 1e-7 * float(np.max(abs(column))))
        )
    hits = np.logical_and.reduce(tests)
    return hits if hits.any() else None


def follow(r: Realization, q: Claim, first: Leg, tails, ledger) -> dict:
    """Require each confirmed material leg in one common active context."""
    start = active(r, first, q.source)
    if start is None:
        return {"result": "ambiguous" if first.linked else "untied"}
    if first.entry == q.target:
        return {"result": "direct", "knot": int(np.flatnonzero(start)[0])}
    hits = []
    possible_bypass = False
    for path in tails:
        bypass = q.actor != "internal" and q.actor not in path
        possible_bypass |= bypass
        mask = start.copy()
        choices = []
        for edge in pairwise(path):
            options = ledger.get(edge, [])
            if not options:
                mask[:] = False
                break
            choices.append(options)
            mask &= np.logical_or.reduce([v for _, v in options])
        if mask.any():
            ix = int(np.flatnonzero(mask)[0])
            steps = [next(i for i, w in links if w[ix]) for links in choices]
            detail = {
                "path": list(path),
                "knot": ix,
                "processes": [first.index, *steps],
            }
            if bypass:
                return {"result": "other_stage", "routes": [detail]}
            hits.append(detail)
    if not hits or possible_bypass:
        return {"result": "ambiguous"}
    return {"result": "mediated", "routes": hits}


def exclusive(r: Realization, q: Claim) -> dict:
    """Require a nonempty set of transfers and examine every possible bypass."""
    if q.kind != "exclusive_production":
        raise ValueError("Expected a transfer requirement")
    if r.model is None or r.endpoint != "rate":
        return verdict("unresolved", "no_process_ledger")
    legs = network(r)
    possible = {(a.donor, a.entry) for a in legs}
    ledger: dict[Edge, list] = defaultdict(list)
    for a in legs:
        mask = active(r, a, None)
        if mask is not None:
            ledger[a.donor, a.entry].append((a.index, mask))
    items = []
    for a in legs:
        f = r.model.flows[a.index]
        if q.source not in f.factors or a.donor == q.target:
            continue
        if a.entry == q.target:
            tails = [(a.entry,)]
        else:
            tails = [
                p for p in graph.paths(possible, a.entry, q.target) if a.donor not in p
            ]
        if not tails:
            continue
        item = follow(r, q, a, tails, ledger)
        items.append({"index": a.index, "entry": a.entry, "donor": a.donor, **item})
    tags = {x["result"] for x in items}
    if tags & {"direct", "other_stage"}:
        return verdict("conflict", "specific_flow_bypass", entries=items)
    if tags == {"mediated"}:
        return verdict("consistent", "all_entries_mediated", entries=items)
    return verdict(
        "unresolved",
        "membership_uncertain" if items else "no_identified_transfer",
        entries=items,
    )


def feedback(r: Realization, q: Claim, earlier: dict) -> dict:
    """A repeated vertex may connect both legs before reaching the endpoint."""
    if earlier["basis"] != "no_ordered_route":
        return earlier
    edges = r.profile.declared
    for a in r.participants(q):
        outgoing = graph.paths(edges, a, q.target)
        if outgoing and any(
            q.target not in p[1:] for p in graph.paths(edges, q.source, a)
        ):
            return verdict("unresolved", "feedback_before_target", actor=a)
    return earlier
