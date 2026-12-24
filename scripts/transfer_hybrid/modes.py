"""Realize generic hidden routes as exact continuous-time modes on held commands."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import cos, exp, sin, sqrt

import numpy as np
from scipy.signal import lfilter

from scripts.graph_release.search import Edit, Problem
from scripts.graph_release.topology import Fact, Graph

from .operators import NATIVE, transform, variable
from .signals import MODES, drivers

DAMPED = ("ring", "velocity")
FIXED = ("direct", "integral")
BASE_ZETA = 0.2


@dataclass(frozen=True, order=True)
class Term:
    """Rates are per sample. A physical rate is rate divided by sample interval."""

    driver: str
    mode: str
    op: str = "X"
    after: bool = False
    rate: float = 1.0
    scale: float = 1.0
    zeta: float = BASE_ZETA

    def __post_init__(self):
        if (
            self.mode not in (*MODES, "direct")
            or not 0 < self.rate <= 4
            or not 0.01 <= self.zeta < 1
            or not 0.05 <= self.scale <= 10
            or (self.after and (self.mode == "direct" or self.op == "X"))
        ):
            raise ValueError("Invalid state or argument")

    @property
    def role(self):
        return self.driver, self.mode

    @property
    def choice(self):
        return self.driver, self.mode, self.op, self.after

    @property
    def dimension(self):
        if self.mode == "direct":
            return 0
        return 1 if self.mode in ("integral", "lag") else 2

    @property
    def cost(self):
        return 1 + self.dimension + int(self.op != "X") + int(variable(self.op))

    def unit(self, **args):
        return replace(self, **args)

    def record(self):
        return asdict(self)


def mode(x: np.ndarray, form: str, k: float, zeta: float = BASE_ZETA) -> np.ndarray:
    """Sample the exact ZOH flow at left endpoints, including the zero start."""
    if form == "direct":
        return x
    if form == "integral":
        return lfilter([0.0, 1.0], [1.0, -1.0], x)
    if form in DAMPED:
        w = sqrt(1 - zeta * zeta)
        r = exp(-zeta * k)
        c, s = cos(k * w), sin(k * w) / w
        numerator = (
            [0.0, 1 - r * (c + zeta * s), r * r - r * (c - zeta * s)]
            if form == "ring"
            else [0.0, r * s, -r * s]
        )
        return lfilter(numerator, [1.0, -2 * r * c, r * r], x)
    if form not in ("lag", "cascade", "adapt"):
        raise ValueError("Unknown mode")
    e = exp(-k)
    a = -np.expm1(-k)
    z = lfilter([0.0, a], [1.0, -e], x)
    if form == "lag":
        return z
    w = lfilter([0.0, 1.0], [1.0, -e], (k * e) * z + (a - k * e) * x)
    return w if form == "cascade" else z - w


def column(signal: np.ndarray, t: Term) -> np.ndarray:
    if t.after:
        z = mode(signal, t.mode, t.rate, t.zeta)
        out = transform(t.op, z, t.scale)
    else:
        feed = transform(t.op, signal, t.scale)
        out = mode(feed, t.mode, t.rate, t.zeta)
    if not np.isfinite(out).all() or np.max(np.abs(out)) > 1e12:
        raise ValueError("Mode overflow")
    return out


def matrix(signals: dict, terms: tuple[Term, ...]):
    clock = next(iter(signals.values()))
    return np.column_stack(
        [np.ones(clock.size), *(column(signals[t.driver], t).ravel() for t in terms)]
    )


def controls(x, rms):
    if x.shape[-1] != len(rms) or min(rms) <= 0:
        raise ValueError("Unknown channels")
    return drivers(x / np.array(rms))


def graph(terms: tuple[Term, ...], width: int):
    """Compile the pathway, including feedback and every input in a joint drive."""
    import re

    edits = []
    for i, t in enumerate(terms):
        source = re.split(r"[+*-]", t.driver)
        if (
            not set(source) <= {f"x{j + 1}" for j in range(width)}
            or len(source) != len(set(source))
            or len(source) > 2
        ):
            raise ValueError("Invalid dependence")
        z, w = f"z{i}", f"v{i}"
        states = set()
        edges = set()
        target = "y"
        if t.dimension:
            states.add(z)
            target = z
            if t.mode != "integral":
                edges.add((z, z))
            if t.dimension == 2:
                states.add(w)
                edges.update({(w, w), (z, w)})
            if t.mode in DAMPED:
                edges.remove((z, z))
                edges.add((w, z))
                target = w
            if t.mode in ("lag", "integral", "ring", "adapt"):
                edges.add((z, "y"))
            if t.mode in ("cascade", "velocity", "adapt"):
                edges.add((w, "y"))
        edges.update((u, target) for u in source)
        sub = Graph(frozenset(states), frozenset(edges))
        edits.append(Edit(f"term{i}", sub, t.cost - t.dimension, sub.states))
    prob = Problem(Graph(), tuple(edits))
    indices = tuple(range(len(terms)))
    g = prob.graph(indices)
    facts = g.support(frozenset({"y"}))
    if any(Fact(s, "y") not in facts for s, _ in g.edges if s.startswith("x")):
        raise ValueError("Unreachable input")
    return {
        "dimension": len(g.states),
        "cost": prob.cost(indices),
        "edges": [list(e) for e in sorted(g.edges)],
        "facts": [list(f) for f in sorted(facts)],
    }


def pulse(term: Term, gain: float, n: int) -> dict:
    """Conditional predictions on a standardized driver, with other terms fixed."""
    signal = np.ones((2, n))
    signal[1] *= 2
    try:
        v = column(signal, term) * gain
    except (ArithmeticError, ValueError):
        return {"sign": None, "doubling": None}
    peak = v[np.arange(2), np.argmax(np.abs(v), axis=1)]
    if abs(peak[0]) < 1e-12:
        return {"sign": None, "doubling": None}
    ratio = float(abs(peak[1] / peak[0]))
    return {
        "sign": "positive" if peak[0] > 0 else "negative",
        "doubling": "less" if ratio < 1.8 else "more" if ratio > 2.2 else "twice",
        "ratio": ratio,
        "peaks": peak.tolist(),
    }


def agrees(s: dict, facts: dict):
    return all(s[k] == "open" or s[k] == facts[k] for k in ("sign", "doubling"))


def ordinary(t: Term) -> bool:
    return t.op in NATIVE
