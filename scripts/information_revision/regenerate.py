"""Bounded replacement of contradicted initial structures, without any fitted point."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from itertools import islice, zip_longest

from scripts.feedback_paths import graph, nominate
from scripts.graph_release import locks
from scripts.joint_construction import bounds

from . import edits, ports

DEPTH = 4
BEAM = 12
MAX_NEW = 512


def _interleave(streams):
    for level in zip_longest(*streams):
        yield from (v for v in level if v is not None)


def _offers(location, m):
    """Cold starts always come from the native initializer, never a fitted parent."""

    def rate(*keys, kind="level"):
        return graph.Flow(("+" + location.receiver,), kind, tuple(keys), True)

    u = location.carrier
    y = location.receiver
    one = rate(u)
    even = rate(u, u)
    yield edits.Blueprint(location, "linear", (), (one,))
    yield edits.Blueprint(location, "quadratic", (), (one, even))
    if len(m.hidden) < 2:
        z = f"z{len(m.hidden) + 1}"
        into = graph.Flow(("+" + z,), "level", (u,))
        drain = graph.Flow(("-" + z,), "level", (z,))
        yield edits.Blueprint(location, "relay", (into, drain), (rate(z),))
        yield edits.Blueprint(
            location, "relay_then_quadratic", (into, drain), (rate(z), rate(z, z))
        )
        power = graph.Flow(("+" + z,), "level", (u, u))
        yield edits.Blueprint(location, "power_then_relay", (power, drain), (rate(z),))
    yield edits.Blueprint(location, "power2", (), (even,))
    yield edits.Blueprint(location, "modulated", (), (rate(u, y),))
    yield edits.Blueprint(
        location, "quadratic_modulation", (), (rate(u, y), rate(u, u, y))
    )
    for kind in ("hill", "sat", "tanh", "sin"):
        yield edits.Blueprint(location, kind, (), (rate(u, kind=kind),))


def _schedule(ev, parent):
    return _interleave(
        [_offers(port, parent) for port in ports.opportunities(ev, parent)]
    )


def _drop_sequence(m):
    """Prefer deleting free constants and single-effect extras to tied transfers."""

    def priority(i):
        f = m.flows[i]
        return (
            len(f.effects),
            bool(f.factors),
            not f.free,
            any(s[1:] in f.factors and s[0] == "-" for s in f.effects),
            f.canonical({}),
        )

    return sorted(range(len(m.flows)), key=priority)


def _rotate(items):
    """Within a feasibility tier, explore forms across inherited priority ranks."""
    groups = defaultdict(deque)
    for c in items:
        groups[c.changes[-1]["mode"]].append(c)
    queues = list(groups.values())
    while queues:
        for q in queues:
            yield q.popleft()
        queues = [q for q in queues if q]


@dataclass(frozen=True)
class Candidate:
    model: graph.Model
    root: str
    order: int
    changes: tuple
    gap: int

    def record(self):
        return {
            "key": self.model.key,
            "base": self.root,
            "history": list(self.changes),
            "pending": self.gap,
        }


def generate(problem, ev, roots, occupied, needed, obs=None):
    """A fixed beam can resolve several simultaneous minimal witness sets."""
    if not 0 <= needed <= 10 or len(roots) > 10:
        raise ValueError("Unexpected regeneration budget")
    if not needed or ev.impossible or ev.errors:
        return [], {"status": "no_slots" if not needed else "outside_scope"}
    beam = []
    for i, m in enumerate(roots):
        if ports.forbidden(problem, m.edges):
            continue
        n = len(ev.missing(m.edges))
        if n:
            beam.append(Candidate(m, m.key, i, (), n))
    selected = []
    seen = set(occupied)
    details = []
    for _ in range(DEPTH):
        if not beam or len(selected) >= needed:
            break
        attempts = Counter()
        survivors = []

        def each(node):
            for proposal in _schedule(ev, node.model):
                yield node, proposal

        work = _interleave([each(node) for node in beam])
        for node, proposal in islice(work, MAX_NEW):
            m = node.model
            child, removed, why = edits.eligible(
                problem, ev, m, proposal, _drop_sequence(m)
            )
            if why:
                attempts[why] += 1
                continue
            key = child.key
            if key in seen:
                attempts["duplicate"] += 1
                continue
            seen.add(key)
            if obs is not None and bounds.screen(child, obs)["excluded"]:
                attempts["other_joint_bound"] += 1
                continue
            gap = len(ev.missing(child.edges))
            if gap >= node.gap:
                attempts["no_improvement"] += 1
                continue
            descriptor = asdict(proposal.port) | {
                "mode": proposal.mode,
                "removed": list(removed),
            }
            survivors.append(
                Candidate(
                    child, node.root, node.order, (*node.changes, descriptor), gap
                )
            )
            attempts["partial" if gap else "complete"] += 1
        survivors.sort(key=lambda c: (c.gap, c.order, c.model.cost))
        complete = _rotate([c for c in survivors if not c.gap])
        selected.extend(islice(complete, needed - len(selected)))
        partial = [c for c in survivors if c.gap]
        beam = list(islice(_rotate(partial), BEAM))
        details.append(
            {
                "counters": dict(sorted(attempts.items())),
                "kept": [c.record() for c in beam],
            }
        )
    return selected, locks.plain(
        {
            "status": "complete" if len(selected) == needed else "unfilled",
            "steps": details,
            "winners": [c.record() for c in selected],
        }
    )


def offer(m, mode, start):
    return locks.plain(
        asdict(nominate.Option("history/" + mode, m, start, "algorithm"))
    )
