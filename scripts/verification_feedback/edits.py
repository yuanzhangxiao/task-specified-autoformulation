"""Local transformations on declared roles, without access to names or fit grades.

Every edited field is a *new hypothesis*. Only revalidated, fitted hypotheses
may affect selection. The same iterator is used for both construction policies.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from itertools import pairwise, product

from scripts.feedback_paths import graph
from scripts.feedback_paths.graph import Flow, Model
from scripts.feedback_paths.public import Brief
from scripts.flow_verifier.language import CHAINS, Claim
from scripts.joint_construction.compose import term, tie


def changed(
    m: Model,
    *,
    erase: Iterable[tuple[str, str]] = (),
    rewrite: tuple[str, ...] = (),
    add: tuple[Flow, ...] = (),
    unify: bool = False,
) -> Model:
    """Keep unrelated endpoints, even if a process served multiple balances."""
    cut = set(erase)
    fs = []
    for f in m.flows:
        keep = tuple(
            s
            for s in f.effects
            if s[1:] not in rewrite and not any((x, s[1:]) in cut for x in f.factors)
        )
        if keep:
            fs.append(replace(f, effects=keep))
    fs.extend(add)
    return replace(m, flows=tie(fs) if unify else tuple(fs))


def orient(m: Model, actor: str, kind: str) -> Model:
    if actor not in m.z:
        return m
    return replace(
        m,
        hidden=tuple(
            kind if v == actor else h for v, h in zip(m.z, m.hidden, strict=True)
        ),
    )


def participants(b: Brief, m: Model, q: Claim):
    if q.actor not in ("internal", "none"):
        yield m, q.actor
        return
    for a in (*m.z, *b.y):
        if a not in {q.source, q.target}:
            yield m, a
    if len(m.z) < 2:
        extra = replace(m, hidden=(*m.hidden, "stock"))
        yield extra, extra.z[-1]


def relay(m: Model, q: Claim, a: str):
    s, t = q.source, q.target
    first, last = (s, a), (a, t)
    gain = q.kind == "gain_via"
    opposes = q.kind == "removal_via"
    stock = orient(m, a, "stock")
    if a in m.z:
        yield "orient", stock
    for shape in ("level", "sat", "hill"):
        incoming = term("+" + a, s, shape=shape)
        outgoing = term(("-" if opposes else "+") + t, a)
        for state in [stock] if gain or opposes else [m, stock]:
            yield "drive", changed(state, erase=(first,), add=(incoming,))
            yield "return", changed(state, erase=(last,), add=(outgoing,))
            yield "join", changed(state, erase=(first, last), add=(incoming, outgoing))
            if a in m.z:
                yield (
                    "turnover",
                    changed(
                        state,
                        erase=(last,),
                        rewrite=(a,),
                        add=(incoming, term("-" + a, a), outgoing),
                    ),
                )
                for acts in ((a,), (t, a)):
                    f = term(("+" if gain else "-") + t, *acts, also="-" + a)
                    yield (
                        "tie",
                        changed(
                            state,
                            erase=(last,),
                            rewrite=(a,),
                            add=(incoming, term("-" + a, a), f),
                        ),
                    )
    if opposes:
        # Positive supply and a joint sink allow opposing action with either sign
        # of the net return loop. The stock identity remains a hypothesis.
        for shape in ("level", "sat", "hill", "inhibit"):
            f = term("-" + t, t, a, shape=shape, also="-" + a)
            if a in m.z:
                yield (
                    "tie",
                    changed(
                        stock,
                        erase=(last,),
                        rewrite=(a,),
                        add=(term("+" + a), term("-" + a, a), f),
                    ),
                )


def losses(m: Model, q: Claim, a: str):
    y = q.target
    stock = orient(m, a, "stock")
    for shape, factors in product(
        ("level", "sat", "hill", "inhibit"), [(y, a), (y, y, a), (a, y)]
    ):
        loss = term("-" + y, *factors, shape=shape, also="-" + a)
        yield "tie", changed(stock, erase=((a, y), (a, a)), add=(loss,))
        if a in m.z:
            for extra in ((), (term("+" + a, y),)):
                yield (
                    "supply",
                    changed(
                        stock,
                        rewrite=(a,),
                        erase=((a, y),),
                        add=(loss, term("+" + a), term("-" + a, a), *extra),
                    ),
                )


def accumulate(m: Model, q: Claim, a: str):
    s, y = q.source, q.target
    if a not in m.z:
        return
    # Try the two possible orientations of an integration or feedback law.
    for plus, minus in [("+", "-"), ("-", "+")]:
        inflow = term(plus + a, y)
        state = orient(m, a, "signed")
        yield "integrate", changed(state, rewrite=(a,), add=(inflow,))
        for width in ("level", "tanh", "sin"):
            force = term(minus + y, a, shape=width)
            for drive in ((), (term("+" + y, s, free=True),)):
                yield (
                    "oppose",
                    changed(
                        state,
                        rewrite=(a,),
                        erase=((a, y), (s, y)) if drive else ((a, y),),
                        add=(inflow, force, *drive),
                    ),
                )
                if q.kind == "opposing_recovery":
                    yield (
                        "anchor",
                        changed(
                            state,
                            rewrite=(a,),
                            erase=((a, y), (s, y)) if drive else ((a, y),),
                            add=(inflow, term("+" + a, free=True), force, *drive),
                        ),
                    )


def transfer(b: Brief, m: Model, q: Claim):
    """Route a source-scaled, donor-consuming flow through one stage.

    The removal of the output by the same driver is a separate process.
    """
    s, y = q.source, q.target
    for existing in (*m.z, *b.y):
        if existing in (s, y, q.actor):
            continue
        for state, stage in participants(b, m, q):
            if stage == existing:
                continue
            donor, stage_stock = (
                existing,
                orient(orient(state, existing, "stock"), stage, "stock"),
            )
            for modifier in [(), (y,)]:
                into = term("-" + donor, *modifier, s, donor, also="+" + stage)
                release = term("-" + stage, stage, also="+" + y)
                # Remove only the candidate production incident on this pair.
                # A separate negative, fixed-sign clearance must survive.
                kept = []
                for f in m.flows:
                    drop = s in f.factors and (
                        ("+" + y in f.effects or (f.free and "-" + y in f.effects))
                        or "-" + donor in f.effects
                    )
                    if drop:
                        continue
                    if stage in m.z and any(e[1:] == stage for e in f.effects):
                        continue
                    if stage in f.factors and "+" + y in f.effects:
                        continue
                    kept.append(f)
                yield "stage", replace(stage_stock, flows=(*kept, into, release))


def prohibit(m: Model, q: Claim):
    """Explore single cuts of candidate routes. Absence still needs proof."""
    for route in graph.paths(m.edges, q.source, q.target):
        if q.actor not in ("internal", "none") and q.actor not in route[1:-1]:
            continue
        for s, t in pairwise(route):
            yield "cut", changed(m, erase=((s, t),))


def local(b: Brief, m: Model, q: Claim):
    q.bind(b.u, b.y)
    s, y = q.source, q.target
    if q.role == "optional":
        return
    if q.role == "forbidden":
        yield from prohibit(m, q)
        return
    if q.kind == "exclusive_production":
        yield from transfer(b, m, q)
    if q.kind in {"path", "negative_path"}:
        for shape in ("level", "tanh", "sat"):
            effect = "-" if q.kind == "negative_path" else "+"
            edge = term(effect + y, s, shape=shape, free=q.kind == "path")
            yield "sign", changed(m, erase=((s, y),), add=(edge,))
    if q.actor == "none" and q.kind != "weakening":
        return
    for root, a in participants(b, m, q):
        if q.kind in CHAINS:
            yield from relay(root, q, a)
        elif q.kind == "common_loss":
            yield from losses(root, q, a)
        elif q.kind in {"accumulated_opposition", "opposing_recovery", "weakening"}:
            if q.kind != "weakening":
                yield from accumulate(root, q, a)
            if a in root.z:
                for sign, anti in [("+", "-"), ("-", "+")]:
                    x = orient(root, a, "signed")
                    law = (term(sign + a, y), term("-" + a, a), term(anti + y, a))
                    yield "feedback", changed(x, rewrite=(a,), erase=((a, y),), add=law)
