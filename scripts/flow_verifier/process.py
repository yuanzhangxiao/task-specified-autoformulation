"""Process joins and universal entry checks on a typed transfer network."""

from __future__ import annotations

from itertools import pairwise

from scripts.feedback_paths import graph
from scripts.hypothesis_selection import evidence

from .actors import Realization, verdict
from .language import Claim


def endpoints(f: graph.Flow, gain: float) -> tuple[set[str], set[str]]:
    """Recover the actual direction, including a fitted free signed coefficient."""
    negative = {v[1:] for v in f.effects if (gain > 0) == v.startswith("-")}
    positive = {v[1:] for v in f.effects} - negative
    return negative, positive


def common_loss(r: Realization, q: Claim) -> dict:
    """One rate occurrence, two sinks and nontrivial dependence on the actor."""
    if r.model is None or r.endpoint != "rate":
        return verdict("unresolved", "no_process_ledger")
    if not any(graph.paths(r.profile.declared, a, q.target) for a in r.participants(q)):
        return verdict("conflict", "no_possible_participant_influence")
    for j, (f, g) in enumerate(zip(r.model.flows, r.gains, strict=True)):
        if (
            not g
            or f.shape == "sin"
            or not set(f.factors) <= r.safe
            or len(f.effects) != 2
        ):
            continue
        sinks, _ = endpoints(f, g)
        for a in r.participants(q):
            if sinks != {a, q.target} or a not in f.factors or not sinks <= r.safe:
                continue
            point = r.sample(((a, q.target), (a, a)), f.factors)
            if point is not None and r.activity is not None:
                # Some nonlinear products have a zero derivative at an isolated
                # point. Require a varying actor and a monotone factor there.
                if max(r.activity.points[a]) <= min(r.activity.points[a]) or (
                    f.shape == "inhibit"
                    and f.factors[0] == a
                    and f.factors.count(a) > 1
                ):
                    continue
                return verdict(
                    "consistent", "same_loss_rate", index=j, actor=a, knot=point
                )
    return verdict("unresolved", "no_joint_loss_witness")


def scaled(f: graph.Flow, driver: str, donor: str) -> bool:
    """Sufficient conditions for positive proportionality and donor dependence."""
    if f.factors.count(driver) != 1 or donor not in f.factors:
        return False
    if f.shape == "level":
        return True
    first = f.factors[0]
    return (
        first != driver
        and f.shape != "sin"
        and not (first == donor and f.shape == "inhibit")
    )


def _tails(r: Realization, entry: str, donor: str, q: Claim):
    """An entry is upstream only if it can contribute without reusing its donor."""
    if entry == q.target:
        return [(entry,)]
    return [
        p
        for p in graph.paths(r.profile.declared, entry, q.target)
        if q.source not in p and donor not in p
    ]


def _stage(r: Realization, q: Claim, f: graph.Flow, donor: str, entry: str, tails):
    if entry == q.target:
        if r.sample((), f.factors) is not None:
            return {"result": "direct"}
        return {"result": "ambiguous"}
    hits = []
    for path in tails:
        if evidence.polarity(r.profile, path) != "+":
            continue
        j = r.sample(tuple(pairwise(path)), f.factors)
        if j is not None:
            hits.append({"path": list(path), "knot": j})
    if q.actor != "internal":
        # A named stage is a cut on every path used by this flow. The absence
        # of a positive witness for a bypass does not itself prove the cut.
        if any(q.actor not in h["path"] for h in hits):
            return {"result": "other_stage", "routes": hits}
        if any(q.actor not in p for p in tails):
            return {"result": "ambiguous"}
    if hits:
        return {"result": "mediated", "routes": hits}
    return {"result": "ambiguous"}


def entries(r: Realization, q: Claim) -> list[dict]:
    """Scope the universal quantifier to transfers, not every edge of a driver.

    A release with the same donor signature but no tied depletion rate could
    represent another allocation of the material. Do not assume it is harmless.
    """
    if r.model is None:
        return []
    s, t = q.source, q.target
    results = []
    potential = []
    for i, (f, g) in enumerate(zip(r.model.flows, r.gains, strict=True)):
        if not g or s not in f.factors:
            continue
        sinks, sources = endpoints(f, g)
        if not sources:
            continue
        for entry in sorted(sources):
            if not sinks:
                potential.append((i, entry, f))
                continue
            donor = next(iter(sinks))
            if donor in (s, t) or donor not in f.factors:
                continue
            paths = _tails(r, entry, donor, q)
            if not paths:
                continue
            item = {"index": i, "donor": donor, "entry": entry}
            if (
                not set(f.factors) <= r.safe
                or not scaled(f, s, donor)
                or donor not in r.safe
            ):
                results.append(item | {"result": "ambiguous"})
            else:
                results.append(item | _stage(r, q, f, donor, entry, paths))
    donors = {r0["donor"] for r0 in results}
    for i, entry, f in potential:
        if entry != t and q.actor == "internal":
            continue
        for a in sorted(donors.intersection(f.factors)):
            if _tails(r, entry, a, q):
                results.append(
                    {"index": i, "donor": a, "entry": entry, "result": "untied"}
                )
    return results


def exclusive(r: Realization, q: Claim) -> dict:
    """Require existence and a universal condition on the same class of entries."""
    if r.model is None or r.endpoint != "rate":
        return verdict("unresolved", "no_process_ledger")
    items = entries(r, q)
    outcomes = {row["result"] for row in items}
    if outcomes & {"direct", "other_stage"}:
        return verdict("conflict", "specific_flow_bypass", entries=items)
    if outcomes == {"mediated"}:
        return verdict("consistent", "all_entries_mediated", entries=items)
    return verdict(
        "unresolved",
        "membership_uncertain" if items else "no_identified_transfer",
        entries=items,
    )
