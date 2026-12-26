"""Finite, inspectable search before any new parameter optimization."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import chain

import numpy as np

from scripts.feedback_paths import graph, nominate
from scripts.feedback_paths.public import Brief

from . import bounds, compose, requirements
from .compose import Idea

STRUCTURES = 10


def directions(brief: Brief, rows: list[dict]) -> dict:
    """Suggest an orientation from isolated rises or falls, without new claims."""
    votes = defaultdict(list)
    for r in rows:
        signals = r["inputs"] | r["auxiliaries"]
        moving = [
            u
            for u in brief.u
            if brief.keys[u] in signals and np.ptp(signals[brief.keys[u]]) > 0
        ]
        if len(moving) != 1:
            continue
        (u,) = moving
        change = np.diff(signals[brief.keys[u]])
        i = int(np.flatnonzero(change)[0])
        for y in brief.y:
            v = r["targets"][brief.keys[y]]
            dv = v[i + 1] - v[i]
            if abs(dv) > 1e-10 * np.ptp(v):
                votes[u, y].append(int(np.sign(dv * change[i])))
    return {s: int(np.sign(sum(w))) for s, w in sorted(votes.items())}


def compress(idea: Idea):
    """When over capacity, try an integrator or a shared gain before giving up."""
    m = idea.model
    if len(m.flows) <= graph.MAX_FLOWS:
        yield idea
        return
    if idea.source == "qwen":
        return
    integrator = tuple(
        f
        for f in m.flows
        if not (
            len(f.effects) == 1
            and f.effects[0][0] == "-"
            and f.effects[0][1:] in m.z
            and f.factors == (f.effects[0][1:],)
        )
    )
    for label, flows in (("no-leak", integrator), ("ties", compose.tie(m.flows))):
        if len(flows) <= graph.MAX_FLOWS:
            yield replace(
                idea, label=idea.label + "/" + label, model=replace(m, flows=flows)
            )


def gate_sinks(idea: Idea, obs: bounds.Observations):
    """Try first-order loss in the depleted output instead of a bare sink."""
    if idea.family not in {"feedback", "integral", "transformed"}:
        return
    gated = []
    for f in idea.model.flows:
        end = f.effects[0]
        t = end[1:]
        if (
            len(f.effects) == 1
            and not f.free
            and end.startswith("-y")
            and t in obs.nonnegative
            and len(f.factors) == 1
            and t not in f.factors
            and set(f.factors) <= obs.nonnegative
        ):
            f = replace(f, factors=(*f.factors, t))
        gated.append(f)
    if tuple(gated) != idea.model.flows:
        yield Idea(
            "sink",
            idea.label + "/bounded-loss",
            replace(idea.model, flows=tuple(gated)),
        )


def generate(ds, needs, orientation, seeds, obs):
    proposals = chain(
        compose.sketches(seeds, ds, needs, obs),
        compose.feedback_ideas(ds, needs, orientation),
        compose.exchange_ideas(ds, needs),
        compose.cascade_ideas(ds, needs),
    )
    for idea in proposals:
        for compact in compress(idea):
            yield compact
            yield from gate_sinks(compact, obs)


def nomination(
    brief: Brief,
    ds: list[dict],
    claims: list[dict],
    seeds: dict[str, graph.Model],
    rows: list[dict],
    *,
    clean: bool,
):
    """Minimize missing witnesses, diversify structures, then use the two starts.

    Family quotas never let an incomplete construction displace one with
    witnesses for the entire checklist. Numerical rechecking is mandatory.
    """
    needs = requirements.read(brief, claims)
    obs = bounds.observe(brief, rows, clean=clean)
    orientation = directions(brief, rows)
    outcomes = {}
    candidates = {}
    counts = Counter()
    groups = defaultdict(list)
    for idea in generate(ds, needs, orientation, seeds, obs):
        counts["emitted"] += 1
        m = idea.model
        key = m.key
        if key in outcomes:
            counts["duplicate"] += 1
            continue
        rec = {"name": idea.label, "family": idea.family, "source": idea.source}
        outcomes[key] = rec
        try:
            m.validate(brief)
        except ValueError as exc:
            counts["invalid"] += 1
            rec["invalid"] = str(exc)
            continue
        s = bounds.screen(m, obs)
        rec["screen"] = s
        if s["excluded"]:
            counts["excluded"] += 1
            continue
        gaps = requirements.gaps(m, needs, obs)
        rec["missing"] = [asdict(g) for g in gaps]
        counts["screened"] += 1
        counts["joint"] += int(not gaps)
        candidates[key] = idea
        groups[len(gaps), idea.family].append(key)

    # A named source and a process restriction are different hypotheses.
    # Keep a broad first pass before adding variants of the same construction.
    default = (
        "sketch",
        "repair",
        "feedback",
        "transfer",
        "shared",
        "sink",
        "return",
        "transformed",
        "integral",
        "readout",
        "gated",
        "pool",
    )
    if any(n.kind == "adaptation" for n in needs):
        default = ("integral", "sink", "feedback", "transformed", "readout", *default)
    order = tuple(dict.fromkeys(default))
    pool = []
    for n in sorted({n for n, _ in groups}):
        eligible = [f for f in order if groups.get((n, f))]
        preference = eligible
        if any(r.kind == "adaptation" for r in needs):
            # Alternate integrating and relaxing forms within the same tier.
            preference = [
                f
                for f in (
                    "integral",
                    "sink",
                    "transformed",
                    "feedback",
                    "integral",
                    "readout",
                    *eligible,
                )
                if f in eligible
            ]
        while any(groups[n, f] for f in eligible):
            for family in preference:
                if groups[n, family]:
                    pool.append(groups[n, family].pop(0))
    if len(pool) != len(candidates):
        raise ValueError("Unregistered family")
    if not pool:
        raise ValueError("No candidate survived structural screening")
    slots = {}
    for key in pool[:STRUCTURES]:
        idea = candidates[key]
        for start in (0, 1):
            slots[f"j{len(slots):02}"] = nominate.Option(
                idea.label, idea.model, start, idea.source
            )
    proof = {
        "counts": dict(counts),
        "reversals": obs.reversals,
        "direction": [[u, y, a] for (u, y), a in orientation.items()],
        "ideas": outcomes,
        "priority": pool,
        "budget": 2 * STRUCTURES,
    }
    return slots, proof
