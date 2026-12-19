"""A finite grammar of differential laws with continuous response times.

Rows are used for weak, local fitting only. All prediction and acceptance
require a separately solved initial-value problem.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.signal import lfilter

from .search import Edit
from .topology import Graph

UNARY = ("linear", "square", "cube", "saturation", "hill", "hyperbolic", "sine")
VARIABLE = ("saturation", "hill", "hyperbolic", "sine")
LAGS = ("identity", "lag", "serial", "after")
POLICY = {
    "rate_grid": (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0),
    "shape_grid": (0.5, 2.0, 8.0),
    "width": 16,
    "max_terms": 6,
    "max_cost": 16,
    "max_work": 12000,
    "shortlist": 9,
    "max_rollout_fits": 16,
    "conventions": ("left", "linear"),
    "max_cols": 2400,
    "min_active": 1.0e-7,
    "stride": 3,
    "verify": 8,
    "calls": 60,
    "secondary_calls": 24,
    "max_models": 3,
    "version": "flow-1",
}


@dataclass(frozen=True, order=True)
class Atom:
    """One RHS contribution, optionally modulated by the current output."""

    transform: str
    names: tuple[str, ...] = ()
    state: str = "identity"
    modulated: bool = False

    def __post_init__(self):
        k = 0 if self.transform == "one" else 2 if self.transform == "product" else 1
        if (
            self.transform not in (*UNARY, "one", "product")
            or len(self.names) != k
            or len(set(self.names)) != k
            or self.state not in LAGS
            or type(self.modulated) is not bool
            or (self.state == "after" and k != 1)
            or (self.transform == "one" and self.state != "identity")
        ):
            raise ValueError("Unknown or incoherent response operator")

    @property
    def depth(self) -> int:
        return 2 if self.state == "serial" else int(self.state != "identity")

    @property
    def shape(self) -> bool:
        return self.transform in VARIABLE

    @property
    def price(self) -> int:
        return (
            1
            + int(self.transform not in ("linear", "one"))
            + int(self.modulated)
            + int(self.shape)
            + int(self.depth > 0)
        )

    def edit(self, y: str, index: int) -> Edit:
        hidden = [f"af_{y}_{index}_{k}" for k in range(self.depth)]
        edges = {(source, [*hidden, y][0]) for source in self.names}
        if self.modulated:
            edges.add((y, y))
        for j, name in enumerate(hidden):
            edges.update(((name, name), (name, [*hidden, y][j + 1])))
        g = Graph(frozenset(hidden), frozenset(edges))
        return Edit(f"{y}_{index}", g, self.price, frozenset(hidden))

    def key(self) -> list:
        return [self.transform, list(self.names), self.state, self.modulated]

    @classmethod
    def parse(cls, v: list) -> Atom:
        if (
            not isinstance(v, list)
            or len(v) != 4
            or not isinstance(v[1], list)
            or not all(isinstance(name, str) for name in v[1])
        ):
            raise ValueError("Malformed contribution")
        return cls(v[0], tuple(v[1]), v[2], v[3])


def base(y: str) -> Graph:
    return Graph(frozenset({y}), initial=frozenset({(y, y)}))


def geometry(c: dict, rows: list, info: dict) -> dict:
    """Allocate rates by duration and sampling, without labels or units."""
    step = max(max(np.diff(r["time"])) for r in rows) / info["duration"]
    cap = float(min(500.0, 2.0 * POLICY["stride"] / step))
    return info | {
        "max_rate": cap,
        "min_rate": min(0.05, cap / 100),
        "external": sorted(c["inputs"] + c["auxiliaries"] + c["covariates"]),
    }


def dictionary(c: dict, info: dict, y: str) -> list[Atom]:
    """Generate operations uniformly for all named signals and legal predictors."""
    drivers = sorted(info["external"] + c["parents"][y])
    terms = [
        Atom("one"),
        Atom("linear", (y,)),
        Atom("square", (y,)),
        Atom("cube", (y,)),
        Atom("linear", (y,), "lag"),
    ]
    for u in drivers:
        terms.extend(Atom(transform, (u,)) for transform in UNARY)
        terms.extend(
            Atom(transform, (u,), modulated=True)
            for transform in ("linear", "square", "saturation")
        )
        if u in c["covariates"]:
            continue
        for kind in ("lag", "serial"):
            terms.append(Atom("linear", (u,), kind))
        terms.append(Atom("linear", (u,), "lag", True))
        for op in ("saturation", "hill", "square"):
            terms.extend([Atom(op, (u,), "lag"), Atom(op, (u,), "after")])
    for pair in combinations(drivers, 2):
        terms.extend((Atom("product", pair), Atom("product", pair, "lag")))
    return terms


def parameter_seeds(term: Atom, info: dict) -> list[tuple[float, ...]]:
    """A grid initializes continuous parameters. The rollout optimizes them."""
    rates = [r for r in POLICY["rate_grid"] if r <= info["max_rate"]]
    if not rates:
        rates = [info["max_rate"] / 2]
    parts = [(r,) for r in rates] if term.depth else [()]
    if term.shape:
        return [(*a, k) for a in parts for k in POLICY["shape_grid"]]
    return parts


def transform(kind: str, x, q, lib=np):
    """Same analytic nonlinearities for NumPy, CasADi and the printed equations."""
    if kind == "linear":
        return x
    if kind == "square":
        return x * x
    if kind == "cube":
        return x * x * x
    if kind == "saturation":
        return x / (1 + q * lib.fabs(x))
    if kind == "hill":
        return x * x / (1 + (q * x) ** 2)
    if kind == "hyperbolic":
        return lib.tanh(q * x)
    if kind == "sine":
        return lib.sin(q * x)
    raise ValueError("Unknown unary operator")


def _filter(u, v, gap, rate):
    """Exact exponential update on each affine forcing interval from zero."""
    q = gap * rate
    change = -np.expm1(-q)
    latter = 1 - change / q
    tiny = q < 1.0e-4
    z = q[tiny]
    latter[tiny] = z * (0.5 - z * (1 / 6 - z * (1 / 24 - z / 120)))
    inc = u * change + (v - u) * latter
    if np.ptp(gap) < 1.0e-12 * np.mean(gap):
        next_values = lfilter([1.0], [1.0, -np.exp(-q[0])], inc)
    else:
        next_values = np.zeros_like(gap)
        value = 0.0
        for i in range(len(gap)):
            value = np.exp(-q[i]) * value + inc[i]
            next_values[i] = value
    return np.r_[0.0, next_values[:-1]], next_values


def _column(
    term: Atom, seed: tuple, points: dict, cache: dict, dt: np.ndarray, y: str
) -> np.ndarray:
    """Approximate the interval mean of an operator on the observed curve."""
    names = term.names
    op = term.transform
    if not names:
        return np.ones_like(dt)
    u, v = points[names[0]]
    q = seed[-1] if term.shape else 1.0
    if op == "product":
        a, b = points[names[1]]
        u, v = u * a, v * b
    elif term.state != "after":
        u, v = transform(op, u, q), transform(op, v, q)
    if term.depth:
        inner = "linear" if term.state == "after" else op
        param = q if term.shape and term.state != "after" else None
        for i in range(term.depth):
            key = (names, inner, param, seed[0], i)
            if key not in cache:
                cache[key] = _filter(u, v, dt, seed[0])
            u, v = cache[key]
        if term.state == "after":
            u, v = transform(op, u, q), transform(op, v, q)
    if term.modulated:
        a, b = points[y]
        u, v = u * a, v * b
    return (u + v) * 0.5


@dataclass(frozen=True)
class Design:
    """Pooled integral equations. Columns are unstandardized for reporting."""

    atoms: tuple[Atom, ...]
    seeds: tuple[tuple[float, ...], ...]
    x: np.ndarray
    delta: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray


def design(rows: list, c: dict, info: dict, y: str, rule: str) -> Design:
    if rule not in POLICY["conventions"]:
        raise ValueError("Unknown sample convention")
    variants = [
        (a, v) for a in dictionary(c, info, y) for v in parameter_seeds(a, info)
    ]
    if len(variants) > POLICY["max_cols"]:
        # Round-robin within the resource bound, never truncate by channel prefix.
        groups = [
            [(a, v) for v in parameter_seeds(a, info)] for a in dictionary(c, info, y)
        ]
        variants = [
            g[j] for j in range(max(map(len, groups))) for g in groups if j < len(g)
        ][: POLICY["max_cols"]]
    return columns(rows, info, y, rule, variants)


def columns(rows: list, info: dict, y: str, rule: str, variants: list) -> Design:
    """Use the same quadrature for discrete nominees and fitted operators."""
    matrices = []
    deltas = []
    sizes = []
    for row in rows:
        time = np.array(row["time"], float)
        dt = np.diff(time) / info["duration"]
        scales = info["scale"]
        known = row["inputs"] | row["auxiliaries"] | row["targets"]
        points = {}
        for k, col in known.items():
            v = np.array(col, float) / scales[k]
            right = v[:-1] if (rule == "left" and k in info["external"]) else v[1:]
            points[k] = (v[:-1], right)
        for k, col in row["covariates"].items():
            a = np.full(dt.shape, col / scales[k])
            points[k] = (a, a)
        cache = {}
        x = np.column_stack(
            [_column(atom, seed, points, cache, dt, y) for atom, seed in variants]
        )
        matrices.append(x * dt[:, None])
        deltas.append(np.diff(row["targets"][y]) / scales[y])
        sizes.append(len(dt))
    mat = np.vstack(matrices)
    target = np.concatenate(deltas)
    if not np.isfinite(mat).all() or not np.isfinite(target).all():
        raise ArithmeticError("Nonfinite local response")
    return Design(
        tuple(a for a, _ in variants),
        tuple(s for _, s in variants),
        mat,
        target,
        np.cumsum(np.r_[0, sizes[:-1]]),
        np.asarray(sizes),
    )
