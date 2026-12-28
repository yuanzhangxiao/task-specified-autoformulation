"""Build a common, pre-fit menu from public typed roles and one fitted parent.

No verdict, candidate name, grade or identifier reaches this module. Operators
are applied to each applicable relation independently of its current status.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace

from scripts.feedback_paths import graph, nominate
from scripts.flow_verifier import language
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.independent_verifier.training import Training
from scripts.joint_construction import bounds, requirements, search
from scripts.process_evidence import balance, order, proposals

from . import edits, screen

# Hints for the older constructor, never replacements for the exact predicates.
HINTS = {
    "gain_via": "positive_relay",
    "route_via": "hidden_relay",
    "negative_path": "decreases_rate",
    "removal_via": "return_loop",
    "common_loss": "shared_loss",
    "weakening": "negative_loop",
    "exclusive_production": "limited_production",
    "opposing_recovery": "adaptation",
}


@dataclass(frozen=True)
class Task:
    t: Training
    claims: tuple[language.Claim, ...]
    obs: bounds.Observations
    certificates: list
    hints: tuple[requirements.Need, ...]

    @classmethod
    def make(cls, t, program: language.Program):
        if t.noisy or not t.measured.all():
            raise ValueError("Dense clean training needed for these screens")
        claims = tuple(sorted({q for _, q in program.binding}))
        hints = tuple(
            sorted(
                {
                    requirements.Need(HINTS[q.kind], q.source, q.target)
                    for q in claims
                    if q.role == "required" and q.kind in HINTS
                }
            )
        )
        obs = proposals.observe(t.brief, t.data, t.rows)
        certs = order.build(t.brief, t.rows, t.data.info["sd"], clean=True)
        return cls(t, claims, obs, certs, hints)


def option(m: graph.Model, family: str, source: str, *, initial=None) -> dict:
    return {
        "model": asdict(m),
        "family": family,
        "source": source,
        "seeds": [initial, None],
        "screen": None,
    }


def neighboring(m: graph.Model):
    """Allow coefficient sharing, response changes and simplification on any field."""
    yield "share", replace(m, flows=edits.tie(m.flows))
    for i, f in enumerate(m.flows):
        head, tail = m.flows[:i], m.flows[i + 1 :]
        yield "remove", replace(m, flows=(*head, *tail))
        if f.factors:
            for shape in ("level", "sat", "hill", "tanh", "sin", "log", "inhibit"):
                if shape != f.shape:
                    yield (
                        "transform",
                        replace(m, flows=(*head, replace(f, shape=shape), *tail)),
                    )


def extras(task: Task, counts: Counter):
    """Use shared balance and observation regressions only for compatible roles."""
    t = task.t
    b, d = t.brief, t.data
    stocks = set()
    for q in task.claims:
        if q.role != "required":
            continue
        y = q.target
        if q.kind in {"common_loss", "removal_via"} and y not in stocks:
            rows, total = proposals._losses(b, d, {"target": y})
            counts["stock_regressions"] += total
            stocks.add(y)
            for r in rows:
                # Reversing the factors can make the hidden stock nonlinear.
                # _losses groups such rows separately with a placeholder zero.
                # Only the other rows have an actual regression error.
                yield {k: r[k] for k in ("model", "seeds")} | {
                    "screen": None if r["family"] == "reversed" else r["screen"],
                    "source": "rebuild",
                    "family": "shared_balance",
                }
        if q.kind == "opposing_recovery" and q.actor == "internal":
            variants, total = balance.shortlist(b, d, q.source, y)
            counts["response_regressions"] += total
            for rank, (error, spec, initial) in enumerate(variants):
                yield {
                    "readout": asdict(spec),
                    "family": "readout_balance",
                    "source": "rebuild",
                    "seeds": initial,
                    "screen": float(error),
                    "rank": rank,
                }
        if q.kind in {"accumulated_opposition", "opposing_recovery"} and len(b.y) <= 2:
            for r in proposals._feedback(
                b, d, t.rows, task.hints, q.kind == "opposing_recovery"
            ):
                yield {k: r[k] for k in ("model", "seeds")} | {
                    "source": "rebuild",
                    "family": "accumulator",
                    "screen": None,
                }


def proposals_for(task: Task, trial: dict, counts: Counter):
    t = task.t
    b = t.brief
    m = graph.restore(b, trial["option"]["model"])
    point = trial["result"]["theta"]
    # Prefer the moment-based starting points if identical structures recur.
    yield from extras(task, counts)
    for q in task.claims:
        if q.role == "required" and q.kind in {
            "accumulated_opposition",
            "opposing_recovery",
        }:
            for n, p in proposals.simplify(
                b, m, point, q.target, q.kind == "opposing_recovery"
            ):
                yield option(n, "reduction", "local", initial=p)
        for k, n in edits.local(b, m, q):
            yield option(n, k, "local")
    for k, n in neighboring(m):
        yield option(n, k, "neighbor")
    if b.u and len(b.y) <= 2:
        ds = nominate.preferences(b, t.data, None)
        votes = search.directions(b, t.rows)
        for idea in search.generate(ds, task.hints, votes, {}, task.obs):
            yield option(idea.model, "joint_" + idea.family, "rebuild")


def options(task: Task, trial: dict):
    """Record each exclusion, including aliases of previous structures."""
    b = task.t.brief
    source = graph.restore(b, trial["option"]["model"])
    counts = Counter()
    dropped = Counter()
    items = {}
    for r in proposals_for(task, trial, counts):
        counts["emitted"] += 1
        if "model" in r:
            try:
                m = graph.restore(b, r["model"])
            except ValueError as exc:
                dropped["invalid " + str(exc)] += 1
                continue
            key = m.key
            if key in items or key == source.key:
                dropped["duplicate"] += 1
                continue
            before = bounds.screen(m, task.obs)
            if before["excluded"]:
                dropped["incompatible_order"] += 1
                continue
            floor = float(order.bound(m, task.obs, task.certificates))
            delta = screen.distances(source, m)
            cost = m.cost
            missing = [
                i
                for i, q in enumerate(task.claims)
                if not screen.possible(m, q, task.obs)
            ]
        else:
            from scripts.process_evidence.coordinates import Link

            spec = Link.restore(b, r["readout"])
            key = ids.content_hash(r["readout"])
            if key in items:
                dropped["duplicate"] += 1
                continue
            delta = None
            cost = spec.cost
            floor = 0.0
            missing = [
                i
                for i, q in enumerate(task.claims)
                if not (
                    q.kind == "opposing_recovery"
                    and q.source == spec.source
                    and q.target == spec.target
                    and q.actor == "internal"
                    and q.role == "required"
                )
            ]
        items[key] = r | {
            "key": key,
            "cost": cost,
            "distance": delta,
            "floor": floor,
            "miss": missing,
        }
    if len(items) + sum(dropped.values()) != counts["emitted"]:
        raise ValueError("Unaccounted construction work")
    return locks.plain(
        {
            "options": items,
            "counts": dict(counts),
            "dropped": dict(dropped),
            "claims": [asdict(q) for q in task.claims],
            "basis": source.key,
            "certificates": [c.summary() for c in task.certificates],
        }
    )
