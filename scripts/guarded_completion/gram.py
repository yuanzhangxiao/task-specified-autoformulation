"""Reparameterize complete polynomial boundary blocks without adding terms."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations_with_replacement

import numpy as np

from scripts.feedback_paths import integrate
from scripts.function_revision import field, optimize
from scripts.graph_completion import numeric, offers
from scripts.graph_release import locks
from scripts.information_revision.waveforms import Responses
from scripts.robust_transfer import models, solver
from scripts.robust_transfer.surgery import Seed

from . import certificate as cert


@dataclass(frozen=True)
class Block:
    """Fields are ordered by the lower triangle of the augmented moment matrix."""

    terms: tuple[int, ...]
    signs: tuple[int, ...]
    order: int

    def weights(self):
        i, j = np.tril_indices(self.order)
        return np.asarray(self.signs, dtype=float) * np.where(i == j, 1.0, 2.0)

    def initialize(self, start, cap):
        x = np.asarray(start)[list(self.terms)]
        i, j = np.tril_indices(self.order)
        matrix = np.zeros((self.order, self.order))
        matrix[i, j] = matrix[j, i] = x / self.weights()
        vals, axes = np.linalg.eigh(matrix)
        shifted = (axes * np.maximum(vals, 0.0)) @ axes.T
        root = np.linalg.cholesky(shifted + np.eye(self.order) * ridge(cap))
        bound = np.sqrt(0.45 * cap / self.order)
        return np.clip(root[i, j], -bound, bound), bound

    def image(self, vector, cap):
        """Chain rule from a vector of triangular entries to actual gains."""
        n = self.order
        i, j = np.tril_indices(n)
        lower = np.zeros((n, n))
        lower[i, j] = vector
        q = lower @ lower.T + np.eye(n) * ridge(cap)
        w = self.weights()
        derivative = (i[:, None] == i) * lower[j[:, None], j] + (
            j[:, None] == i
        ) * lower[i[:, None], j]
        return w * q[i, j], w[:, None] * derivative


def ridge(cap):
    return np.ldexp(float(cap), -40)


def _components(links):
    """Distinct nonzero diagonal variables must form disjoint complete blocks."""
    rest = {k for k, other in links if k == other}
    while rest:
        node = min(rest)
        group = {node}
        while True:
            prev = len(group)
            group.update(
                x for edge in links if any(i in group for i in edge) for x in edge
            )
            if prev == len(group):
                break
        members = sorted(group)
        if any(q not in links for q in combinations_with_replacement(members, 2)):
            raise ValueError("incomplete_block")
        rest -= group
        yield members


def support(g, roles):
    blocks = []
    remove = set()
    for role in roles:
        seen = {}
        for idx, sign, key in cert.sources(g, role):
            f = g.flows[idx]
            if not f.free or len(f.effects) != 1 or key in seen:
                raise ValueError("unsupported_boundary_ties")
            seen[key] = (idx, sign)
        # With all arguments unrestricted, a missing square requires the
        # entire corresponding row of the positive semidefinite form to vanish.
        live = {}
        for key, pair in seen.items():
            if any((k, k) not in seen for k in key):
                remove.add(pair[0])
            else:
                live[key] = pair
        for group in _components(live):
            slots = [
                live[group[j], group[i]]
                for i, j in zip(*np.tril_indices(len(group)), strict=True)
            ]
            blocks.append(
                Block(
                    tuple(i for i, _ in slots), tuple(s for _, s in slots), len(group)
                )
            )
    return blocks, remove


def proposal(t, point):
    """Project only the boundary terms, retaining every other fitted start."""
    g = models.restore(t.brief, point["model"])
    if point.get("addition") is not None or any(f.shape != "level" for f in g.flows):
        raise ValueError("unsupported_graph")
    roles = cert.states(t, g)
    if not roles:
        raise ValueError("no_nonnegative_face")
    old = point["result"]["theta"]
    _, remove = support(g, roles)
    reduced = replace(
        g, flows=tuple(f for i, f in enumerate(g.flows) if i not in remove)
    )
    reduced.validate(t.brief)
    blocks, again = support(reduced, roles)
    if again:
        raise ValueError("incomplete_reduction")
    seed = Seed(
        offers.plain(reduced), [v for i, v in enumerate(old) if i not in remove], None
    )
    offer = offers.Offer(point["source"], seed, point["result"]["loss"])
    offers.check_flow(t, offer)
    return offer, blocks, sorted(remove)


@dataclass(frozen=True)
class Map:
    x: np.ndarray
    low: np.ndarray
    high: np.ndarray
    blocks: tuple[Block, ...]
    cap: float
    # The inherited solver checks this for a *change of dimension*.
    block = None

    @classmethod
    def make(cls, t, f, offer, blocks):
        lo, hi = field.bounds(f, t.data, False)
        x = np.array(offer.seed.theta, dtype=float)
        cap = offers.cap(t)
        for q in blocks:
            where = list(q.terms)
            if np.any(lo[where] > -cap) or np.any(hi[where] < cap):
                raise ValueError("unsupported_gain_bounds")
            init, bound = q.initialize(x, cap)
            lo[where], hi[where], x[where] = -bound, bound, init
        return cls(x, lo, hi, tuple(blocks), cap)

    def image(self, x):
        y = x.copy()
        jac = np.eye(len(y))
        for block in self.blocks:
            idx = list(block.terms)
            values, part = block.image(x[idx], self.cap)
            y[idx] = values
            jac[np.ix_(idx, idx)] = part
        return y, jac


def solve(ev, offer, blocks):
    """One registered bounded optimization and its normal mesh audits."""
    t = ev.t
    f = offers.check_flow(t, offer)
    kernel = integrate.Integrator(f, t.data.mesh, integrate.CHECK, tangent=True)
    obj = numeric.Objective(
        t, f, kernel.run, Responses(ev, ev.pairs) if ev.pairs else None
    )
    coords = Map.make(t, f, offer, blocks)
    try:
        obj.fit(coords)
    except optimize.FAILURES as exc:
        obj.status = type(exc).__name__
    successes = list(optimize._shortlist(obj.points))
    return locks.plain(
        {
            "audits": [solver.simulate(t, f, v) for v in successes],
            "work": obj.log() | {"audits": len(successes)},
            "status": obj.status,
            "optimality": obj.optimality,
            "progress": optimize.progress(obj.points, obj.status),
        }
    )
