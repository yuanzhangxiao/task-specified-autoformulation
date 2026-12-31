"""Candidate generation by public role. Delete whole processes, never one endpoint."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from scripts.feedback_paths import fit, graph
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import optimize
from scripts.graph_release import locks
from scripts.joint_fitting import recovery
from scripts.protected_functions import diagnosis

from . import models


@dataclass(frozen=True)
class Seed:
    model: dict
    theta: list[float]
    addition: dict | None
    link: dict | None = None
    cut: dict | None = None

    @classmethod
    def parent(cls, row: dict) -> Seed:
        return cls(row["model"], row["result"]["theta"], row["addition"])

    def identity(self) -> str:
        return ids.content_hash([self.model, self.theta, self.addition])


def retarget(problem, seed: Seed, *, drop=None, latent=None, pair=None) -> Seed:
    """Explicit coordinate transport by original process and hidden state indices."""
    if drop is not None and latent is not None:
        raise ValueError("Only a single removal is allowed")
    t = problem.data
    b = t.brief
    base = models.build(b, seed.model, seed.addition)
    g = base.model
    p = models.allowed(t, base, seed.theta, seed.addition is not None)
    if latent is not None and latent not in g.z:
        raise ValueError("Missing latent")
    if drop is not None and not 0 <= drop < len(g.flows):
        raise ValueError("Missing process")
    keep = [
        j
        for j, v in enumerate(g.flows)
        if j != drop
        and latent not in v.factors
        and all(e[1:] != latent for e in v.effects)
    ]
    if seed.link and seed.link["index"] not in keep:
        raise ValueError("Cannot remove the new link")
    surviving = [s for s in g.z if s != latent]
    rename = {s: f"z{i + 1}" for i, s in enumerate(surviving)}

    def alias(a):
        if a == latent:
            raise ValueError("Removed participant of a retained function")
        return rename.get(a, a)

    hidden = tuple(g.hidden[g.z.index(s)] for s in surviving)
    flows = []
    for j in keep:
        v = g.flows[j]
        flows.append(
            replace(
                v,
                effects=tuple(e[0] + alias(e[1:]) for e in v.effects),
                factors=tuple(alias(a) for a in v.factors),
            )
        )
    add = seed.addition
    if add is not None:
        add = add | {
            "target": alias(add["target"]),
            "axes": [a | {"name": alias(a["name"])} for a in add["axes"]],
        }
    gains = [p[i] for i in keep]
    link = seed.link and seed.link | {"index": keep.index(seed.link["index"])}
    if pair is not None:
        u, y = pair
        if u not in b.u or y not in b.y or u in diagnosis.ancestors(g.edges, y) or link:
            raise ValueError("Only one missing input route may be added")
        link = {"source": u, "target": y, "index": len(flows), "replaced": drop}
        flows.append(graph.Flow(("+" + y,), "level", (u,), True))
        gains.append(0.0)
    raw = locks.plain(asdict(graph.Model(hidden, tuple(flows))))
    if not hidden:
        models.require_scope(problem.context)
    field = models.build(b, raw, add)
    widths = [p[base.widths[j]] for j in keep if j in base.widths]
    starts = [
        p[base.initials[base.states.index(s)]]
        for s in surviving
        if base.states.index(s) in base.initials
    ]
    theta = [*gains, *widths, *starts] + ([p[-1]] if add else [])
    point = models.allowed(t, field, theta, add is not None)
    cut = None if pair else {"latent": latent, "process": drop, "keep": keep}
    return Seed(raw, point.tolist(), add, link, cut)


def activation(t, seed: Seed, endpoint: dict | None) -> set[str]:
    """Classify inactivity from the net differential graph, never a raw coefficient."""
    if not endpoint or "edges" not in endpoint:
        return set()
    edges = {(e["source"], e["target"]) for e in endpoint["edges"] if e["active"]}
    known = set().union(*(diagnosis.ancestors(edges, y) for y in t.brief.y))
    return set(models.restore(t.brief, seed.model).z) - known


def check(problem, parent: Seed, floor: dict, **change):
    """Screen with no coefficient optimization. Preserve even failed receipts."""
    t = problem.data
    info = {"edit": change, "rollout": False, "loss": None}
    try:
        candidate = retarget(problem, parent, **change)
        bounds = models.floor(t, candidate.model)
    except ValueError as exc:
        return None, info | {"declined": str(exc)}
    info.update(floor=bounds, proposal=candidate.identity())
    if any(bounds[y] > floor[y] + 1e-11 for y in t.brief.y):
        return None, info | {"declined": "increased_structural_floor"}
    f = models.build(t.brief, candidate.model, candidate.addition)
    info["rollout"] = True
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = recovery.assess(t.brief, t.data, f, np.array(candidate.theta))
        info["issues"] = result["issues"]
        if "loss" in result and np.isfinite(result["loss"]):
            info["loss"] = result["loss"]
    except optimize.FAILURES as exc:
        info["issues"] = [type(exc).__name__]
    return candidate, info


def _rank(item) -> float:
    value = item["loss"]
    return float("inf") if value is None else value


def direct(problem, base: Seed, evidence: dict):
    """Reserve the direct input even when products rank first."""
    count = len(base.model["flows"])
    floor = models.floor(problem.data, base.model)
    audit = []
    for obs in evidence["witnesses"]:
        pair = obs["source"], obs["target"]
        offers = []
        for j in range(count) if count == graph.MAX_FLOWS else [None]:
            child, screen = check(problem, base, floor, drop=j, pair=pair)
            audit.append(screen)
            if child:
                offers.append((_rank(screen), child))
        if offers:
            return min(offers, key=lambda v: v[0])[1], audit
    return base, audit


def smaller(problem, seed: Seed, endpoint: dict | None):
    """Prioritize inactive latents. Rank within a category by frozen replay loss."""
    t = problem.data
    g = models.restore(t.brief, seed.model)
    inactive = activation(t, seed, endpoint)
    floor = models.floor(t, seed.model)
    audit, choices = [], []
    for change in [
        *({"latent": z} for z in g.z),
        *({"drop": i} for i in range(len(g.flows))),
    ]:
        child, screen = check(problem, seed, floor, **change)
        group = (0 if change["latent"] in inactive else 1) if "latent" in change else 2
        audit.append(screen | {"priority": group})
        if child is not None:
            choices.append(((group, _rank(screen)), child))
    picked = []
    seen = set()
    for _, child in sorted(choices, key=lambda v: v[0]):
        key = models.restore(t.brief, child.model).key
        if key not in seen:
            picked.append(child)
            seen.add(key)
        if len(picked) == 2:
            break
    return picked, audit


def blend(t, seed: Seed, index: int) -> Seed:
    f = models.build(t.brief, seed.model, seed.addition)
    native = fit.initialize(f, t.data, index)[0]
    if seed.addition:
        native[-1] = 0.0
    p = models.allowed(t, f, (native + seed.theta) * 0.5, seed.addition is not None)
    return replace(seed, theta=p.tolist())
