"""Finite proposals on a common complete template, independent of objective."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations_with_replacement

import numpy as np

from scripts.feedback_paths import graph, integrate
from scripts.graph_completion import offers, project
from scripts.guarded_completion import certificate, gram
from scripts.robust_transfer import models
from scripts.robust_transfer.surgery import Seed

from . import proof

FIXED = "fixed"
BEND = "bend"
EXCHANGE = "exchange"
MEASURED = "measured"
LIMITS = {FIXED: 4, BEND: 48, EXCHANGE: 24, MEASURED: 12}


@dataclass(frozen=True)
class Attempt:
    offer: offers.Offer
    blocks: tuple[gram.Block, ...]
    origin: str

    def image(self, t):
        f = offers.check_flow(t, self.offer)
        mapping = gram.Map.make(t, f, self.offer, self.blocks)
        theta = mapping.image(mapping.x)[0]
        return f, theta

    def valid(self, t) -> bool:
        _, theta = self.image(t)
        point = {"model": self.offer.seed.model, "result": {"theta": theta}}
        return proof.inspect(t, point)["verified"]


def project_fixed(t, point) -> Attempt:
    """Only the old mathematically forced removals are allowed here."""
    offer, blocks, dropped = gram.proposal(t, point)
    tag = point["slot"] + " drop=" + ",".join(map(str, dropped))
    return Attempt(replace(offer, kind=FIXED), tuple(blocks), tag)


def _new(start: Attempt, name, g, q, widths, reason, *, score=None):
    """All originating templates are polynomial. Preserve true preparations."""
    k = len(start.offer.seed.model["flows"])
    initial = start.offer.seed.theta[k:]
    v = Seed(offers.plain(g), [*map(float, q), *map(float, widths), *initial], None)
    error = start.offer.score if score is None else score
    return Attempt(
        offers.Offer(name, v, error), start.blocks, start.origin + " " + reason
    )


def _swap(flow, k, shape):
    terms = list(flow.factors)
    axis = terms.pop(k)
    if shape == "hill":
        terms.remove(axis)
    return replace(flow, shape=shape, factors=(axis, *terms))


def _bend(start, graph0, changes, label):
    g = replace(
        graph0, flows=tuple(changes.get(i, f) for i, f in enumerate(graph0.flows))
    )
    q = start.offer.seed.theta[: len(g.flows)]
    return _new(start, BEND, g, q, [1.0] * len(changes), label)


def bends(t, start: Attempt):
    """One or more finite-width factors, preserving the whole boundary source.

    The transformations of a vanishing term still vanish on its own face.
    Attenuation of a nonzero source uses inhibition in the recipient only,
    which equals one on that face. Width one gives unit slope for odd shapes.
    """
    g = models.restore(t.brief, start.offer.seed.model)
    if any(f.shape != "level" or len(f.effects) != 1 for f in g.flows):
        raise ValueError("Need a polynomial single-recipient template")
    stock = set(certificate.states(t, g))
    replaceable = []
    for y in sorted(stock):
        gates = {}
        for i, f in enumerate(g.flows):
            if f.effects[0][1:] == y and y not in f.factors and len(f.factors) <= 2:
                gates[i] = replace(f, shape="inhibit", factors=(y, *f.factors))
        if len(gates) > 1:
            yield _bend(start, g, gates, "inhibit-all-" + y)
        for i, drop in gates.items():
            yield _bend(start, g, {i: drop}, "inhibit-" + str(i))
    for i, f in enumerate(g.flows):
        y = f.effects[0][1:]
        if y in stock and y not in f.factors:
            continue
        for k, v in enumerate(f.factors):
            if v in f.factors[:k]:
                continue
            replaceable.append((i, k, v))
            if f.factors.count(v) > 1:
                yield _bend(start, g, {i: _swap(f, k, "hill")}, f"hill-{i}-{k}")
    for mode in ("sat", "tanh", "log"):
        for y in sorted(stock):
            group = {
                i: _swap(g.flows[i], k, mode)
                for i, k, v in replaceable
                if v == y and g.flows[i].effects[0][1:] == y
            }
            if len(group) > 1:
                yield _bend(start, g, group, mode + "-all-" + y)
        for i, k, _ in replaceable:
            yield _bend(start, g, {i: _swap(g.flows[i], k, mode)}, f"{mode}-{i}-{k}")


def _cross(y, axes, stock):
    """Each proposal is zero at the recipient boundary."""
    for k in (1, 2):
        for args in combinations_with_replacement(axes, k):
            yield offers.process(y, (y, *args))
    if y in stock:
        for power in (2, 3):
            yield offers.process(y, (y,) * power, drain=True, free=False)
    for v in (*axes, y):
        for shape in ("sat", "hill", "tanh"):
            yield graph.Flow(("+" + y,), shape, (v, y), True)


def _exchange(start, g, coeff, drop, new, score, tag):
    """Remap all positions when dropping a term from a full graph."""
    carried = [j for j in range(len(g.flows)) if j != drop]
    m = replace(g, flows=(*(g.flows[i] for i in carried), new))
    remapped = tuple(
        replace(b, terms=tuple(carried.index(i) for i in b.terms)) for b in start.blocks
    )
    q = [start.offer.seed.theta[i] for i in carried]
    width = [] if new.shape == "level" else [1.0]
    a = _new(start, EXCHANGE, m, [*q, coeff], width, tag, score=score)
    return replace(a, blocks=remapped)


def exchanges(t, start: Attempt):
    """Screen with observed increments. The trial fit never consumes target paths."""
    f, theta = start.image(t)
    g = f.model
    d = t.data
    sample = project.Samples(t)
    if any(len(v.effects) != 1 or v.shape != "level" for v in g.flows):
        raise ValueError("Need unshared polynomial edits")
    state = integrate.Integrator(f, d.mesh, integrate.CHECK).run(theta)[0]
    if not np.isfinite(state).all() or np.max(np.abs(state)) > 1e6:
        raise ArithmeticError("Unstable hidden projection")
    values = f.values(state, theta)
    prev = np.roll(values, 1, axis=1)
    prev[:, d.mesh.batch.reset.astype(bool)] = f.starts(theta)[:, None]
    basis = sample.x.copy()
    for name in g.z:
        i = f.states.index(name)
        basis[name] = prev[i] + project.NODES[:, None] * (values[i] - prev[i])
    cap = offers.cap(t)

    def col(flow):
        args = flow.factors
        if args:
            v = integrate.shape(flow.shape, basis[args[0]], 1.0, np)
            for a in args[1:]:
                v = v * basis[a]
            v = v.mean(axis=0)
        else:
            v = 1.0
        sign = 1 if flow.effects[0][0] == "+" else -1
        return sign * sample.weight * sample.dt * v

    stock = set(certificate.states(t, g))
    bound = {j for block in start.blocks for j in block.terms}
    slots = {i: col(v) * theta[i] for i, v in enumerate(g.flows)}
    for y in t.brief.y:
        rates = [i for i, v in enumerate(g.flows) if v.effects[0][1:] == y]
        residual = sample.y[y] - sum(slots[i] for i in rates)
        drop = [None]
        if len(g.flows) == graph.MAX_FLOWS:
            drop = [
                i
                for i in rates
                if i not in bound
                and g.flows[i].free
                and len(g.flows[i].factors) > 1
                and y in g.flows[i].factors
            ]
        axes = (*t.brief.u, *(a for a in t.brief.y if a != y), *g.z)
        for k, new in enumerate(_cross(y, axes, stock)):
            c = col(new)
            if (c @ c) <= 1e-24:
                continue
            options = []
            for j in drop:
                removed = residual if j is None else residual + slots[j]
                gain = float(
                    np.clip(c @ removed / (c @ c), -cap if new.free else 0.0, cap)
                )
                loss = removed - gain * c
                score = float((loss @ loss - residual @ residual) / sample.scale[y])
                candidate = _exchange(
                    start, g, gain, j, new, score, f"add-{y}-{k}-remove-{j}"
                )
                try:
                    if models.restore(t.brief, candidate.offer.seed.model).key == g.key:
                        continue
                except ValueError:
                    continue
                options.append(candidate)
            if options:
                yield min(options, key=lambda a: a.offer.score)
