"""A completed algebraic support is reviewed before offering a numerical fit."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from scripts.discovery_llm.protocol import digest
from scripts.feedback_paths import graph
from scripts.graph_release import locks
from scripts.information_revision import ports
from scripts.information_revision.intervals import Intervals
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import models
from scripts.robust_transfer.surgery import Seed

from .trace import Diagnosis, diagnose

CONTROL = "anchor"
CONTINUE = "continue"
REPLACE = ("polynomial", "modulation", "parallel", "square")


@dataclass(frozen=True)
class Square:
    """A positive rate (v' x)^2 as a tied vector of ordinary flow gains."""

    start: int
    names: tuple[str, ...]
    root: tuple[float, ...]

    @property
    def count(self):
        n = len(self.names)
        return n * (n + 1) // 2

    def image(self, v):
        n = len(self.names)
        if np.shape(v) != (n,) or n < 2:
            raise ValueError("Invalid square block")
        jac = np.zeros((self.count, n))
        for pos, (i, j) in enumerate(zip(*np.triu_indices(n), strict=True)):
            jac[pos, i] += 2 * v[j]
            if i != j:
                jac[pos, j] += 2 * v[i]
        return jac @ v / 2, jac


@dataclass(frozen=True)
class Offer:
    kind: str
    seed: Seed
    score: float
    square: Square | None = None

    @property
    def stamp(self):
        return digest(locks.plain(asdict(self)))


def process(tgt: str, terms: tuple[str, ...], *, drain=False, free=True):
    return graph.Flow((("-" if drain else "+") + tgt,), "level", terms, free)


def plain(model: graph.Model):
    return locks.plain(asdict(model))


def valid(p: Problem, ev: Intervals, inherited: graph.Model, model: graph.Model):
    """Test the complete equations. A zero *starting gain* is allowed."""
    try:
        model.validate(p.data.brief)
    except ValueError:
        return "unsupported_graph"
    if why := ports.veto(p, ev, inherited.edges, model.edges):
        return why
    if diagnose(ev, plain(model)).gaps:
        return "still_obstructed"
    return None


def cap(t):
    return float(min(100.0, 6.0 / max(t.data.mesh.batch.delta)))


def prioritize(d: Diagnosis):
    """Order targets by certified floors, with no lexical application names."""
    return sorted({g.target for g in d.gaps}, key=lambda y: (-d.bounds[y]["floor"], y))


def check_flow(t, offer: Offer):
    f = models.build(t.brief, offer.seed.model, None)
    theta = models.allowed(t, f, offer.seed.theta, False)
    if offer.square:
        sq = offer.square
        expected = sq.image(np.array(sq.root))[0]
        where = slice(sq.start, sq.start + sq.count)
        block = f.model.flows[where]
        y = block[0].effects[0][1:]
        if (
            not np.array_equal(theta[where], expected)
            or tuple(
                process(y, (sq.names[i], sq.names[j]))
                for i, j in zip(*np.triu_indices(len(sq.names)), strict=True)
            )
            != block
        ):
            raise ValueError("Square parameterization differs from realized terms")
    return f
