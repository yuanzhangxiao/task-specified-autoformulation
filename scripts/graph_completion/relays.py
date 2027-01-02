"""Profile short memory alternatives with whole-rate sparse polynomial selection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
from math import sqrt

import numpy as np

from scripts.feedback_paths import graph
from scripts.information_revision.intervals import Intervals
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer.surgery import Seed

from . import project as proj
from .offers import (
    REPLACE,
    Offer,
    Square,
    cap,
    check_flow,
    plain,
    prioritize,
    process,
    valid,
)
from .trace import Diagnosis


@dataclass(frozen=True)
class Filter:
    drives: tuple[tuple[str, float], ...]
    rate: float
    degree: int = 1

    def estimates(self, samples):
        if self.degree == 2:
            # Only a proposal. Approximate the power by interpolating its knots.
            driver = sum(c * samples.sides[k] ** 2 for k, c in self.drives)
            return samples.history(driver, self.rate)
        return sum(c * samples.memory[name, self.rate] for name, c in self.drives)


def proposals(samples, focus, kind):
    """One shared memory with an adjustable mixture, or two separate memories."""
    brief = samples.t.brief
    names = tuple(s for s in (*brief.u, *brief.y) if s != focus)
    required = {
        s
        for s, t, k in brief.clauses()
        if k == "delayed_path" and t == focus and s in names
    }
    if kind == "parallel":
        drivers = list(combinations(names, 2))
        if len(names) == 1:
            drivers = [(names[0], names[0])]
        rates = samples.rates[1::2]
        for a, b in drivers:
            for ra, rb in product(rates, repeat=2):
                if a != b or ra < rb:
                    yield (Filter(((a, 1.0),), ra), Filter(((b, 1.0),), rb))
    else:
        for initial in proj.mixed(names):
            # When a measured role must itself drive an intermediate, preserve
            # a place for it even if the first projection is orthogonal to it.
            gains = dict(initial)
            mix = tuple(
                (k, gains.get(k, 0.0)) for k in names if k in gains or k in required
            )
            for rate in samples.rates:
                yield (Filter(mix, rate),)
                if kind == "polynomial":
                    yield (Filter(mix, rate, 2),)


def _terms(samples, name, focus, h, kind):
    base = [*samples.t.brief.u, *(y for y in samples.t.brief.y if y != name), *h]
    linear = [(name,), *((s,) for s in base)]
    quad = proj.powers(base, 2)
    if name != focus:
        return linear
    if kind == "square":
        return None
    if kind == "modulation":
        # Allow level-dependent activation or attenuation, including y*x^2.
        return linear + quad + [(name, *q) for q in [*linear, *quad]]
    return linear + quad


def square_options(samples, focus, h, count):
    """Project a quadratic onto its strongest positive rank-one component.

    Additional terms multiply the dependent state and thus vanish at zero.
    Their signs are estimated, not inferred from the measured domain.
    """
    domain = samples.t.brief.task.domains[samples.t.brief.keys[focus]]
    if domain not in ("positive", "nonnegative"):
        return
    drivers = tuple(samples.t.brief.u) + tuple(
        y for y in samples.t.brief.y if y != focus
    )
    z = next(iter(h))
    for n in (1, 2):
        for active in combinations(drivers, n):
            roles = tuple(sorted((*active, z)))
            factors = proj.powers(roles, 2)
            size = len(factors)
            if size >= count:
                continue
            extra = [
                (focus,),
                *((focus, k) for k in (*drivers, z, focus)),
                *((focus, *q) for q in proj.powers((*drivers, z), 2)),
            ]
            fit = proj.Fit(samples, focus, h, factors + extra)
            for choice in fit.ladder(list(range(size + 1)), count):
                q = np.zeros((len(roles), len(roles)))
                for (a, b), gain in zip(factors, choice.gains[:size], strict=True):
                    i, j = roles.index(a), roles.index(b)
                    q[i, j] += 0.5 * gain
                    q[j, i] += 0.5 * gain
                lam, axes = np.linalg.eigh(q)
                if lam[-1] <= 0:
                    continue
                root = sqrt(lam[-1]) * axes[:, -1]
                root *= np.sign(root[np.argmax(abs(root))])
                maximum = sqrt(0.45 * cap(samples.t))
                root *= min(1.0, maximum / np.max(abs(root)))
                sq = Square(0, roles, tuple(float(a) for a in root))
                gains = sq.image(root)[0]
                x = samples.columns(h, list(choice.terms))
                resid = fit.y - x[:, :size] @ gains
                tail = x[:, size:]
                c = np.linalg.lstsq(tail, resid, rcond=1e-6)[0]
                err = resid - tail @ c
                score = float(err @ err / fit.denom)
                yield proj.Choice(score, choice.terms, tuple(np.r_[gains, c])), sq


def _options(samples, y, focus, h, kind, count):
    if kind == "square" and y == focus:
        yield from square_options(samples, y, h, count)
        return
    eq = proj.Fit(samples, y, h, _terms(samples, y, focus, h, kind))
    for item in eq.ladder([0], count):
        yield item, None
    if y == focus:
        # Dense-to-sparse complements forward pursuit with correlated signals.
        for item in eq.ladder([0], count, removals=count - 1):
            yield item, None


def _assemble(samples, focus, filters, choices):
    """Only predicted states are used by the returned system."""
    processes = []
    theta = []
    max_gain = cap(samples.t)
    block = None
    for y, (row, tied) in choices:
        if tied:
            block = Square(len(processes), tied.names, tied.root)
        for factors, beta in zip(row.terms, row.gains, strict=True):
            drain = factors == (y,)
            processes.append(process(y, factors, drain=drain, free=not drain))
            theta.append(
                float(
                    np.clip(
                        -beta if drain else beta, 0 if drain else -max_gain, max_gain
                    )
                )
            )
    for z, s in filters.items():
        for k, a in s.drives:
            processes.append(process(z, (k,) * s.degree))
            theta.append(s.rate * a)
        processes.append(process(z, (z,), drain=True, free=False))
        theta.append(s.rate)
    g = graph.Model(("signed",) * len(filters), tuple(processes))
    theta.extend([0.0] * len(filters))
    return g, theta, block


def _allocations(sample, focus, kind, filters):
    budget = graph.MAX_FLOWS - sum(1 + len(v.drives) for v in filters.values())
    n = len(sample.t.brief.y)
    per_rate = budget - n + 1
    if per_rate < 2:
        return
    h = {k: f.estimates(sample) for k, f in filters.items()}
    lists = []
    for y in sample.t.brief.y:
        opts = list(_options(sample, y, focus, h, kind, per_rate))
        if not opts:
            return
        lists.append(opts)
    # At most two measured rates in this bounded reassembly. Cost the sum of
    # squared integral defects relative to the energy of each measured change.
    order = sorted(sample.t.brief.y, key=lambda q: q != focus)
    for rows in product(*lists):
        k = sum(len(a.terms) for a, _ in rows)
        if k > budget:
            continue
        picked = dict(zip(sample.t.brief.y, rows, strict=True))
        terms = picked[focus][0].terms
        if not any(set(f).intersection(h) for f in terms):
            continue
        score = sum(a.error for a, _ in rows) / n
        count = k + graph.MAX_FLOWS - budget + len(filters)
        # A small finite-sample complexity charge in the rate proxy only.
        score /= max(0.1, 1.0 - count / sample.t.data.reference.size) ** 2
        if np.isfinite(score):
            yield score, [(y, picked[y]) for y in order]


def _rank(samples, focus, kind, counts):
    for fs in proposals(samples, focus, kind):
        counts["profiles"] += 1
        filters = {f"z{i + 1}": f for i, f in enumerate(fs)}
        ranked = sorted(_allocations(samples, focus, kind, filters), key=lambda r: r[0])
        counts["profiles_scored"] += len(ranked)
        for score, rows in ranked:
            yield score, filters, rows


def menu(p: Problem, ev: Intervals, d: Diagnosis, parent: graph.Model, kind: str):
    """Three distinct legal starts per family, with the entire screen rerun in folds."""
    if kind not in REPLACE:
        raise ValueError("Unknown composition family")
    samples = proj.Samples(p.data)
    b = p.data.brief
    if len(b.y) > 2 or len(b.u) + len(b.y) > 5 or not b.u:
        return [], {"outside_sparse_profile_scope": 1}
    counts = Counter()
    order = []
    for y in prioritize(d):
        order.extend(
            (score, y, fs, rows) for score, fs, rows in _rank(samples, y, kind, counts)
        )
    chosen = []
    seen = set()
    signatures = {}
    backup = []
    for score, y, fs, rows in sorted(order, key=lambda v: v[0]):
        g, theta, block = _assemble(samples, y, fs, rows)
        if g not in signatures:
            signatures[g] = valid(p, ev, parent, g)
        if reason := signatures[g]:
            counts[reason] += 1
            continue
        offer = Offer(kind, Seed(plain(g), theta, None), score, block)
        key = g.key
        if key in seen:
            if len(backup) < 3 and not any(
                a.seed.identity() == offer.seed.identity() for a in [*chosen, *backup]
            ):
                backup.append(offer)
            continue
        chosen.append(offer)
        seen.add(key)
        if len(chosen) == 3:
            break
    chosen = (chosen + backup)[:3]
    for offer in chosen:
        check_flow(p.data, offer)
    return chosen, dict(counts)
