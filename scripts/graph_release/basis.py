"""Finite operators for measured-start input-output ODEs.

A lag is shared by terms driving the same output at the same rate. The
dimensionless gain is learned jointly. Auxiliary inputs are exogenous.
All channel names are data. No formula strings are evaluated.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from math import isfinite

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from autoformalism.research.trajectory_function_fitting import _rows

from .search import Edit
from .topology import Graph

RATES = (-1, 0, 1, 4, 16)
UNARY = ("linear", "difference", "square", "saturation", "sine", "tanh")


@dataclass(frozen=True, order=True)
class Term:
    shape: str
    sources: tuple[str, ...]
    rate: int

    def __post_init__(self):
        count = 0 if self.shape == "one" else (2 if self.shape == "product" else 1)
        if (
            self.shape not in (*UNARY, "one", "start", "product")
            or len(set(self.sources)) != count
            or len(self.sources) != count
            or self.rate not in RATES
            or (self.rate == -1 and self.shape in ("one", "start", "difference"))
        ):
            raise ValueError("Unsupported response term")

    def key(self):
        return [self.shape, list(self.sources), self.rate]

    @classmethod
    def parse(cls, obj):
        if (
            not isinstance(obj, list)
            or len(obj) != 3
            or not isinstance(obj[0], str)
            or not isinstance(obj[1], list)
            or not all(isinstance(s, str) for s in obj[1])
            or type(obj[2]) is not int
        ):
            raise ValueError("Invalid response encoding")
        return cls(obj[0], tuple(obj[1]), obj[2])

    def edit(self, y: str) -> Edit:
        """The first term at a pole buys the dynamic state. Further terms share it."""
        output = y if self.rate < 0 else state(y, self.rate)
        edges = set()
        initial = set()
        extra = frozenset() if output == y else frozenset({output})
        if extra:
            edges.add((output, y))
            if self.rate:
                edges.add((output, output))
        if self.shape != "start":
            edges.update((x, output) for x in self.sources)
        if self.rate < 0 or self.shape in ("start", "difference"):
            initial.update((x, anchor(y)) for x in self.sources)
            if extra:
                edges.add((anchor(y), output))
        label = f"{y}/{self.rate}/{self.shape}/" + "/".join(self.sources)
        price = 1 + int(
            self.shape in ("square", "product", "saturation", "sine", "tanh")
        )
        return Edit(
            label, Graph(extra, frozenset(edges), frozenset(initial)), price, extra
        )


def state(y: str, rate: int) -> str:
    return f"af_mode_{rate}_{y}"


def anchor(y: str) -> str:
    return "af_start_" + y


def base(y: str) -> Graph:
    return Graph(
        frozenset({anchor(y)}), frozenset({(anchor(y), y)}), frozenset({(y, anchor(y))})
    )


def settings(rows: list[dict], contract: dict) -> dict:
    events = _rows(rows, "train")
    scale = {}
    variable = []
    for name in sorted(
        set().union(
            *(contract[k] for k in ("inputs", "auxiliaries", "covariates", "targets"))
        )
    ):
        starts = []
        peak = 0.0
        for r in events:
            if name in r.covariates:
                col = [r.covariates[name]]
            else:
                col = (r.inputs | r.auxiliaries | r.targets)[name]
            starts.append(col[0])
            peak = max(peak, max(map(abs, col)))
        scale[name] = float(peak) if peak > 0.0 else 1.0
        if max(starts) != min(starts):
            variable.append(name)
    duration = float(np.median([e.time[-1] - e.time[0] for e in events]))
    return {"scale": scale, "varying_starts": variable, "duration": duration}


def vocabulary(
    contract: dict, info: dict, y: str, *, expanded: bool
) -> tuple[Term, ...]:
    """Simple response mechanisms first. A failed fit permits nonlinear drives."""
    signals = sorted(
        contract["inputs"]
        + contract["auxiliaries"]
        + contract["covariates"]
        + contract["parents"][y]
    )
    variables = set(info["varying_starts"])
    shapes = [("one", ())]
    shapes.extend(
        ("start", (s,))
        for s in sorted(
            variables.intersection([*contract["targets"], *signals])
            - set(contract["covariates"])
        )
    )
    for s in signals:
        shapes.append(("linear", (s,)))
        shapes.append(("difference", (s,)))
    if expanded:
        shapes.extend((shape, (s,)) for shape in UNARY[2:] for s in signals)
        shapes.extend(("product", pair) for pair in combinations(signals, 2))
    return tuple(
        Term(shape, ns, rate)
        for shape, ns in shapes
        for rate in RATES
        if rate != -1 or shape not in ("one", "start", "difference")
    )


@dataclass(frozen=True)
class Grid:
    """One dense integration mesh and a mapping back to measured knots."""

    time: np.ndarray
    signals: dict[str, np.ndarray]
    starts: dict[str, float]
    stride: int


def grid(event: dict, contract: dict, stride: int) -> Grid:
    """Validate and interpolate only accessible inputs. Never take outcome arrays."""
    if (
        type(stride) is not int
        or not 1 <= stride <= 256
        or set(event) != {"initial", "time", "inputs", "auxiliaries", "covariates"}
    ):
        raise ValueError("Use initial readings and declared signals only")
    for k in ("inputs", "auxiliaries", "covariates", "initial"):
        if set(event[k]) != set(contract["targets" if k == "initial" else k]):
            raise ValueError("Mismatched forecast layout")
    fake = {
        "trajectory_id": "train_grid",
        "time": event["time"],
        "inputs": event["inputs"],
        "auxiliaries": event["auxiliaries"],
        "covariates": event["covariates"],
        "targets": {k: [v] * len(event["time"]) for k, v in event["initial"].items()},
    }
    row = _rows([fake], "train")[0]
    t = np.asarray(row.time, float)
    dt = np.diff(t)
    x = (t[:-1, None] + dt[:, None] * (np.arange(stride) / stride)).ravel()
    refined = np.r_[x, t[-1]]
    if not np.isfinite(refined).all() or np.any(np.diff(refined) <= 0):
        raise ValueError("Unresolvable sample spacing")
    forcings = {
        k: np.interp(refined, t, col)
        for k, col in (row.inputs | row.auxiliaries).items()
    }
    forcings.update({s: np.full_like(refined, v) for s, v in row.covariates.items()})
    start = row.covariates | row.targets
    values = {s: float(v[0]) for s, v in forcings.items()}
    for s, value in start.items():
        values[s] = row.targets[s][0] if s in row.targets else value
    return Grid(refined, forcings, values, stride)


def _drive(mesh: Grid, term: Term, scale: dict) -> np.ndarray:
    op = term.shape
    if op == "one":
        return np.ones(len(mesh.time))
    u = term.sources[0]
    if op == "start":
        return np.full(len(mesh.time), mesh.starts[u] / scale[u])
    x = mesh.signals[u] / scale[u]
    if op == "product":
        v = term.sources[1]
        return x * mesh.signals[v] / scale[v]
    if op == "linear":
        return x
    if op == "difference":
        return x - x[0]
    if op == "square":
        return x * x
    if op == "saturation":
        return x / (1.0 + np.abs(x))
    if op == "sine":
        return np.sin(np.pi * x)
    if op == "tanh":
        return np.tanh(2 * x)
    raise ValueError("Unrecognized operator")


def _filter(t: np.ndarray, x: np.ndarray, rate: int, span: float) -> np.ndarray:
    """Exact integration per linearly interpolated *transformed* input interval."""
    if rate == -1:
        return x - x[:1, :]
    gap = np.diff(t) / span
    if rate == 0:
        return np.vstack(
            (
                np.zeros(x.shape[1]),
                np.cumsum(gap[:, None] * (x[:-1] + x[1:]) * 0.5, axis=0),
            )
        )
    a = gap * rate
    keep = np.exp(-a)
    change = -np.expm1(-a)
    latter = 1.0 - change / a
    small = a < 1.0e-4
    z = a[small]
    latter[small] = z * (0.5 - z * (1.0 / 6 - z * (1.0 / 24 - z / 120)))
    rhs = change[:, None] * x[:-1] + latter[:, None] * np.diff(x, axis=0)
    out = np.zeros_like(x)
    for i in range(1, len(t)):
        out[i] = keep[i - 1] * out[i - 1] + rhs[i - 1]
    return out


def matrix(mesh: Grid, terms: Iterable[Term], info: dict) -> np.ndarray:
    terms = tuple(terms)
    out = np.empty((len(mesh.time), len(terms)))
    for rate in sorted({m.rate for m in terms}):
        ix = [i for i, t in enumerate(terms) if t.rate == rate]
        drive = np.column_stack([_drive(mesh, terms[i], info["scale"]) for i in ix])
        out[:, ix] = _filter(mesh.time, drive, rate, info["duration"])
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite response")
    return out


def solve(
    mesh: Grid,
    equations: list[dict],
    info: dict,
    contract: dict,
    *,
    enforce: bool = True,
) -> dict:
    """Reconstruct predecessors using only the public design and starting values."""
    values = {}
    for eq in equations:
        y = eq["output"]
        terms = [Term.parse(v) for v in eq["terms"]]
        weights = eq["gains"]
        if len(terms) != len(weights) or not all(isfinite(w) for w in weights):
            raise ValueError("Invalid gains")
        curve = mesh.starts[y] + matrix(mesh, terms, info) @ np.asarray(weights, float)
        if not np.isfinite(curve).all():
            raise ArithmeticError("Nonfinite predicted state")
        domain = contract["domains"].get(y)
        if enforce and (
            (domain == "positive" and curve.min() <= 0.0)
            or (domain == "nonnegative" and curve.min() < -1.0e-10)
        ):
            raise ValueError("Model leaves a declared output domain")
        mesh.signals[y] = curve
        values[y] = curve[:: mesh.stride].tolist()
    return values


def features(
    rows: list[dict],
    contract: dict,
    info: dict,
    terms: tuple[Term, ...],
    previous: list[dict],
    stride: int,
) -> np.ndarray:
    columns = []
    for row in rows:
        mesh = grid(inputs(row), contract, stride)
        solve(mesh, previous, info, contract)
        columns.append(matrix(mesh, terms, info)[stride::stride])
    return np.vstack(columns)
