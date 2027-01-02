"""Keep the entire parent while opening parallel routes to gated responses."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict

import numpy as np

from scripts.feedback_paths import graph
from scripts.function_revision import geometry, optimize
from scripts.information_revision import edits, ports, ranking
from scripts.information_revision.intervals import Intervals
from scripts.information_revision.waveforms import Responses
from scripts.integration_audit.training import cone
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import models
from scripts.robust_transfer.surgery import Seed

from .offers import CONTINUE, Offer, process, valid
from .trace import Diagnosis


def crossings(d: Diagnosis, g: graph.Model, states):
    """Consider bridges despite an existing path in the unconditional graph."""
    pairs = {(s, w.target) for w in d.gaps for s in w.sources}
    reverse = {(b, a) for a, b in g.edges}
    for s, t in sorted(pairs):
        reachable = cone(reverse, s)
        upstream = cone(g.edges, t)
        for a in (s, *states):
            for b in states:
                if a != b and a in reachable and b in upstream:
                    yield ports.Port(s, a, b, t)


def _bundles(port, g, obs, speeds):
    yield from edits.generate(port, g, obs.coords, speeds)
    # Complete a low-degree block around a carrier in one operation. Some
    # constituent columns can be uninformative in isolation.
    a, b = port.carrier, port.receiver
    for name in sorted({x for x, y in g.edges if y == b} - {a}):
        terms = [(a,), (a, a), (a, name), (name, name)]
        for j in (0, 1):
            fs = tuple(process(b, k) for k in terms[j:])
            yield edits.Blueprint(port, "paired_power", (), fs)


def menu(p: Problem, ev: Intervals, d: Diagnosis, base: Seed):
    """Allocate at most twelve starts, fully nested at their zero-gain point."""
    t = p.data
    f = models.build(t.brief, base.model, None)
    g = f.model
    counts = Counter()
    if not d.gaps or base.addition:
        return [], {"not_applicable": 1}
    response = Responses(ev, [w.pair() for w in d.gaps])
    try:
        trace = geometry.trace(f, t.data, np.array(base.theta))
        reference = trace.panel.scores(np.empty((len(trace.panel.residual), 0)))
    except optimize.FAILURES as exc:
        return [], {"unusable_tangent_" + type(exc).__name__: 1}
    options = defaultdict(list)
    speeds = edits.rates(t.data)
    for port in crossings(d, g, f.states):
        if not trace.axis(port.carrier):
            counts["constant_carrier"] += 1
            continue
        for item in _bundles(port, g, trace, speeds):
            counts["proposed"] += 1
            child = edits.graph_for(g, item)
            if why := valid(p, ev, g, child):
                counts[why] += 1
                continue
            x = ranking.design(item, trace.coords, t.data.mesh.batch.delta, trace.reset)
            options[port.receiver].append((child, item, x))
    offers = {}
    scored = []
    for receiver, items in options.items():
        try:
            table = trace.project(receiver, np.column_stack([q for _, _, q in items]))
        except optimize.FAILURES as exc:
            counts["projection_" + type(exc).__name__] += len(items)
            continue
        offset = 0
        for child, item, x in items:
            col = table[:, offset : offset + x.shape[1]]
            offset += x.shape[1]
            try:
                report = ranking._score(trace, base, reference, response, item, (), col)
                if report is None or not np.isfinite(report["gain"]):
                    counts["silent"] += 1
                    continue
                seed = edits.transport(t, base, item, ())
            except optimize.FAILURES as exc:
                counts["ineligible_" + type(exc).__name__] += 1
                continue
            key = seed.identity()
            if key in offers:
                counts["duplicate"] += 1
                continue
            offers[key] = Offer(CONTINUE, seed, -float(report["gain"]))
            scored.append(
                {
                    "port": asdict(item.port),
                    "timing": item.timing,
                    "graph": child.key,
                    "gain": report["gain"],
                    "mode": item.mode,
                    "seed": key,
                    "cost": child.cost,
                }
            )
    scored.sort(key=lambda r: (-round(r["gain"], 10), r["cost"], r["mode"], r["seed"]))
    chosen = ranking._diversify(scored, 12)
    counts["ranked"] = len(scored)
    return [offers[v["seed"]] for v in chosen], dict(counts)
