"""Bounded graph edits, shared-flux elimination and observation alternatives."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from scripts.feedback_paths import graph, integrate, nominate
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import bounds, compose, requirements, search

from . import balance, interpret, loss, order, stocks

CAP = 10


def portfolio(b: Brief, records: dict):
    """The best eligible coefficient vector per retained graph."""
    seen = {}
    for key, r in sorted(records.items()):
        if r["result"]["issues"]:
            continue
        m = graph.restore(b, r["option"]["model"])
        score = r["result"]["loss"]
        if m.key not in seen or score < seen[m.key][0]:
            seen[m.key] = (score, key, m, r["result"]["theta"])
    return sorted(seen.values(), key=lambda v: (v[0], v[1]))


def simplify(b, original, point, y, anchored):
    """Remove leakage and optional direct drivers from a returning coordinate.

    Keep all surviving effects, widths and initial conditions aligned.
    """
    old = integrate.Field.build(b, original)
    for z in original.z:
        for driven in (False, True):
            kept = []
            flows = []
            for i, f in enumerate(original.flows):
                allowed = f.shape == "level" and (
                    f.factors == (y,)
                    or (anchored and not f.factors)
                    or (driven and len(f.factors) == 1 and f.factors[0] in b.u)
                )
                effects = tuple(s for s in f.effects if allowed or s[1:] != z)
                if effects:
                    kept.append(i)
                    flows.append(replace(f, effects=effects))
            if tuple(flows) == original.flows:
                continue
            model = replace(original, flows=tuple(flows))
            if (y, z) not in model.edges or (z, y) not in model.edges:
                continue
            initial = [point[i] for i in kept]
            initial.extend(point[old.widths[i]] for i in kept if i in old.widths)
            initial.extend(point[i] for i in old.initials.values())
            yield model, initial


def _flow(m, family, initial=None, origin="", score=0.0):
    return {
        "model": asdict(m),
        "key": m.key,
        "family": family,
        "origin": origin,
        "seeds": [initial, None],
        "screen": float(score),
    }


def _feedback(b, data, rows, needs, anchored):
    ds = nominate.preferences(b, data, None)
    directions = search.directions(b, rows)
    for width, rate in product(
        ("level", "sin", "tanh", "sat"), ("level", "log", "sat")
    ):
        m = compose.feedback(
            ds,
            needs,
            directions,
            feed=True,
            intercept=False,
            damping=False,
            rate=rate,
            hidden_effect=-1,
            drive_memory=False,
            width=width,
            anchor=anchored,
        )
        yield _flow(m, "integrator")


def _losses(b, data, claim):
    y = claim["target"]
    drivers = (
        tuple(
            dict.fromkeys(
                [u for u, t, _ in b.clauses() if t == y and u in b.u] + list(b.required)
            )
        )
        or b.u
    )
    choices, tried = stocks.generate(b, data, y, drivers)
    out = []
    for score, m, start in choices:
        family = (
            "self_limiting"
            if m.flows[0].shape == "inhibit"
            else (
                "replenished"
                if any(f.effects == ("+z1",) and f.factors == (y,) for f in m.flows)
                else "shared"
            )
        )
        out.append(_flow(m, family, start, score=score))
    # Reversing the arguments is distinct when a nonlinear factor acts first.
    # No linear elimination is claimed for the resulting nonlinear stock.
    if b.y == (y,) and drivers:
        for op, extra in product(("inhibit", "sat", "hill"), (False, True)):
            m = stocks.shared(y, "z1", drivers, op, op == "inhibit", extra)
            f = m.flows[0]
            inv = tuple("z1" if s == y else y for s in f.factors)
            m = replace(m, flows=(replace(f, factors=inv), *m.flows[1:]))
            out.append(_flow(m, "reversed"))
    return out, tried


def _extensions(b, data, rows, prior, obs, certificates, bound):
    counts = Counter()
    proposals = []
    needs = interpret.needs(bound)
    evidence = bound["process"]
    strict = interpret.needs(bound, "strict")
    for c in evidence:
        if c["kind"] not in interpret.TRIGGERS:
            continue
        if c["kind"] == "shared_loss":
            options, calls = _losses(b, data, c)
            proposals.extend(options)
            counts["stock_regressions"] += calls
            continue
        adapted = c["kind"] == "adaptation"
        for score, k, m, x in prior:
            for model, initial in simplify(b, m, x, c["target"], adapted):
                proposals.append(_flow(model, "reduction", initial, k, score))
        proposals.extend(_feedback(b, data, rows, needs, adapted))
        if adapted and not any(n.kind == "exclusive_relay" for n in strict):
            options, calls = balance.shortlist(b, data, c["source"], c["target"])
            counts["response_regressions"] += calls
            for score, spec, init in options:
                doc = asdict(spec)
                proposals.append(
                    {
                        "readout": doc,
                        "key": ids.content_hash(doc),
                        "family": "observation",
                        "screen": score,
                        "origin": "",
                        "seeds": init,
                    }
                )
    by_family = {}
    seen = {m.key for _, _, m, _ in prior}
    ledger = []
    for row in proposals:
        counts["emitted"] += 1
        if row["key"] in seen:
            counts["duplicate"] += 1
            continue
        seen.add(row["key"])
        if "model" in row:
            try:
                m = graph.restore(b, row["model"])
            except ValueError:
                counts["invalid"] += 1
                continue
            if bounds.screen(m, obs)["excluded"]:
                counts["excluded"] += 1
                continue
            floor = float(order.bound(m, obs, certificates))
            gaps = [asdict(n) for n in requirements.gaps(m, needs, obs)]
        else:
            # This observation has direct and negative feedback routes, not
            # a separate upstream relay. Other claims cannot be assumed.
            allowed = {"negative_loop", "return_loop", "adaptation"}
            gaps = [asdict(n) for n in needs if n.kind not in allowed]
            floor = 0.0
        summary = {k: row[k] for k in ("key", "family", "screen", "origin")}
        tier = (len(gaps), floor > 1.0e-12)
        record = summary | {"lower_bound": floor, "missing": gaps}
        ledger.append(record)
        counts["accepted"] += 1
        by_family.setdefault(tier, {}).setdefault(row["family"], []).append(row)
    return by_family, counts, ledger


def select(families: dict, limit: int):
    """Round robin within equal structural feasibility and order-bound tiers."""
    selected = []
    for tier in sorted(families):
        group = {k: v[:] for k, v in families[tier].items()}
        priority = [
            "observation",
            "reduction",
            "self_limiting",
            "integrator",
            "replenished",
            "reversed",
            "shared",
            "observation",
            "observation",
        ]
        if set(group) - set(priority):
            raise ValueError("Unregistered family")
        while any(group.values()):
            for key in priority:
                if group.get(key):
                    selected.append(group[key].pop(0))
                    if len(selected) == limit:
                        return selected
    return selected


def observe(b: Brief, data: integrate.Data, rows: list):
    """For ragged clocks retain only the single-event monotonicity screens."""
    if len({len(r["time"]) for r in rows}) == 1:
        return bounds.observe(b, rows, clean=True)
    safe = {y for y in b.y if b.task.domains[b.keys[y]] != "unspecified"}
    for i, u in enumerate(b.u):
        if min(data.mesh.batch.left[i].min(), data.mesh.batch.right[i].min()) >= 0:
            safe.add(u)
    floors = {}
    for y in b.y:
        name = b.keys[y]
        for label, sign in (("+", 1), ("-", -1)):
            floors[y, label] = float(
                np.mean(
                    [
                        bounds.monotone_floor(
                            np.array([r["targets"][name]]), sign, data.info["sd"][name]
                        )
                        for r in rows
                    ]
                )
            ) / len(b.y)
    return bounds.Observations(frozenset(safe), (), floors, True)


def nominate_all(
    b: Brief, data: integrate.Data, rows: list, records: dict, bound: dict
):
    """Use only public roles, training data and typed relations as search inputs."""
    if not bound["triggers"]:
        return {}, {"reason": "no_new_process"}
    prior = portfolio(b, records)
    if not prior:
        return {}, {"reason": "no_refit_comparator"}
    obs = observe(b, data, rows)
    certificates = order.build(b, rows, data.info["sd"], clean=True)
    families, counts, ledger = _extensions(
        b, data, rows, prior, obs, certificates, bound
    )
    edits = select(families, min(CAP, len(prior)))
    controls = [
        _flow(m, "refit", p, k, score) for score, k, m, p in prior[: len(edits)]
    ]
    supported = bool(loss.projections(b, rows, bound["process"]))
    options = {}
    for group, choices in (("refit", controls), ("extend", edits)):
        for i, spec in enumerate(choices):
            for j, initial in enumerate(spec["seeds"]):
                common = {k: v for k, v in spec.items() if k != "seeds"}
                slot = f"{group}-{i:02d}-{j}"
                option = common | {"start": j, "initial": initial}
                options[slot] = option | {"arm": group, "focus": False}
                if supported:
                    options[slot + "-c"] = option | {"arm": group + "-c", "focus": True}
    return options, {
        "counts": dict(counts),
        "screen": ledger,
        "certificates": [q.summary() for q in certificates],
        "retained_graphs": len(prior),
        "structures": len(edits),
    }
