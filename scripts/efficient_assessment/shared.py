"""Reuse fixed upstream trajectories to bound many downstream least squares.

Each job contains one or more settings that the corresponding reference
operator can evaluate together. Every rate combination remains available.
The cheap calculation never supplies fitted coefficients to the selector.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import permutations, product

import numpy as np

from autoformalism.research import formal_task as ft
from scripts.competing_hypotheses import grammar, routes, selection
from scripts.competing_hypotheses.generation import Settings
from scripts.competing_hypotheses.numerics import RATES, Fold, Prediction, linear

from .envelope import bounds

RATE_PAIRS = tuple(permutations(RATES, 2))
SHARES = (0.25, 0.5, 0.75)
BALANCE_GRID = tuple(product(RATE_PAIRS, SHARES))


@dataclass(frozen=True)
class Job:
    graph: int
    index: int
    floor: float


@dataclass
class Work:
    """An index of -1 means the operator emits a whole grid at once."""

    predict: Callable[[Job], Iterable[Prediction]]
    jobs: list[Job] = field(default_factory=list)
    blocks: int = 0
    shared_solves: int = 0
    upstream: int = 0
    fallbacks: int = 0

    def block(self, x, y, mask, rhs):
        """y may have many offsets. Each offset is a column."""
        self.blocks += 1
        r = bounds(x, y, np.array(mask, bool), np.array(rhs, int))
        self.shared_solves += r.solves
        self.fallbacks += int(r.fallback)
        return r.rss


def _stack(f: Fold, targets: tuple[str, ...], terms: dict) -> np.ndarray:
    """Use the same per-target units and post-initial times as fit_score."""
    n = f.fit.sum() * (len(f.time) - 1)
    return np.concatenate(
        [
            terms[y][f.fit, 1:].ravel() / f.scales[y] if y in terms else np.zeros(n)
            for y in targets
        ]
    )


def _score(rss: float, f: Fold) -> float:
    """Reserve extra slack for the base + effect arithmetic of the forward pass."""
    n = f.fit.sum() * (len(f.time) - 1) * len(f.starts)
    value = float(rss / n)
    return max(0.0, value - 1e-9 * (1 + value)) if np.isfinite(value) else 0.0


def _removal(
    program: grammar.Program,
    training: Fold,
    m: ft.Removal,
    *,
    objective: Fold | None = None,
) -> Work:
    """Keep upstream coefficients fixed even when bounding another objective."""
    solver = routes.Removal(training, m)
    f = training if objective is None else objective
    bank = program.bank

    def predict(j: Job):
        yield solver.model(bank[j.graph].choice, *RATE_PAIRS[j.index])

    work = Work(predict)
    external = f.task.names("external_inputs")
    groups = defaultdict(list)
    for i, h in enumerate(bank):
        active = tuple(k for k in external if h.choice["regulator/" + k] == "on")
        groups[active, h.choice["slow"]].append(i)
    u, y = m.measured_rate, m.stock
    dt = f.duration
    baseline = f.signals[m.baseline]
    initial = f.starts[u] - baseline[:, :1] if u else 0.0
    base = {
        y: f.starts[y]
        - dt * ((f.centers[m.baseline] + initial) * f.time + f.lag(m.baseline, 0))
    }
    if u:
        base[u] = baseline + initial
    ys = tuple(base)

    def col(v):
        return _stack(f, ys, v)

    rhs = np.concatenate([f.observed[s].ravel() / f.scales[s] for s in ys]) - col(base)
    fixed = [col({y: np.broadcast_to(f.time, f.shape)})]
    fixed.extend(
        col({y: f.lag(k, 0)}) for k in f.task.names("auxiliaries") if k != m.baseline
    )

    def flux(v, integrated, supply=False):
        term = {y: -dt * integrated}
        if u and not supply:
            term[u] = v
        return col(term)

    for j, (a, b) in enumerate(RATE_PAIRS):
        optional = []
        for k in external:
            optional.extend([col({y: f.lag(k, 0)}), col({y: f.twice(k, 0, b)})])
        for (_, route), graphs in groups.items():
            data = solver.upstream(bank[graphs[0]].choice, a, b)
            source = m.source
            spent = np.sum(
                (
                    (data.model.values[source][f.fit, 1:] - f.observed[source])
                    / f.scales[source]
                )
                ** 2
            )
            columns = fixed.copy()
            if route in ("serial", "supply"):
                columns.append(flux(data.slow, data.slow_integral, route == "supply"))
            elif route == "parallel":
                columns.append(flux(data.bypass, data.bypass_integral))
            elif route.startswith("other/"):
                k = route[6:]
                columns.append(flux(f.lag(k, b), f.twice(k, 0, b)))
            elif route != "none":
                raise ValueError("Unknown loss response")
            x = np.column_stack(
                [*columns, *optional, flux(data.instant, data.integral)]
            )
            masks = []
            for i in graphs:
                p = bank[i].choice
                keep = [True] * len(columns)
                for k in external:
                    opt = p["stock/" + k]
                    keep.extend([opt in ("direct", "both"), opt in ("lag", "both")])
                masks.append([*keep, p["now"] == "on"])
            rss = work.block(x, rhs[:, None], masks, [0] * len(graphs))
            work.jobs.extend(
                Job(i, j, _score(spent + r, f))
                for i, r in zip(graphs, rss, strict=True)
            )
    work.upstream = len(solver._cache)
    return work


def _balance(program: grammar.Program, f: Fold, m: ft.Balance) -> Work:
    """Share a span across source terms and all transport / exchange offsets."""
    roles = grammar.bindings(f.task, m)
    groups = defaultdict(list)
    assigned = []
    for i, h in enumerate(program.bank):
        k = int(h.choice["binding"])
        groups[k].append(i)
        assigned.append(grammar.assigned(h.choice, roles[k]))
    y = m.target

    def offset(p: Settings, u: ft.Assignment, a: float, b: float, share: float):
        e = p["exchange"]
        flows = []
        if e in ("lag", "combined"):
            flows.append(b * f.twice(u.exchange_driver, a, b))
        elif e == "current":
            flows.append(f.lag(u.exchange_driver, a))
        if e in ("proxy", "combined"):
            flows.append(f.lag(u.exchange_auxiliary, a))
        exchange = sum(flows) / len(flows) if flows else 0.0
        transport = f.lag(u.transport, a) if p["transport"] == "on" else 0.0
        return f.starts[y] * np.exp(-a * f.time) + a * (
            share * transport + (1 - share) * exchange
        )

    def keys(s):
        return ("offset",) + {
            "lag": ("lag",),
            "current": ("current",),
            "off": (),
            "proxy": ("proxy",),
            "combined": ("lag", "proxy"),
        }[s]

    def signals(u, a, b):
        x = {
            "offset": f.lag("@constant", a),
            "lag": b * f.twice(u.source_driver, a, b),
            "current": f.lag(u.source_driver, a),
        }
        if u.source_auxiliary:
            x["proxy"] = f.lag(u.source_auxiliary, a)
        return x

    def predict(j):
        p = assigned[j.graph]
        u = roles[int(p["binding"])]
        (a, b), share = BALANCE_GRID[j.index]
        names = {
            "offset": "offset",
            "proxy": "production_aux",
            "current": "production",
            "lag": "production",
        }
        effects = signals(u, a, b)
        terms = {names[k]: {y: effects[k]} for k in keys(p["source"])}
        yield linear(f, {y: offset(p, u, a, b, share)}, terms, (a, b, share))

    work = Work(predict)
    truth = f.observed[y].ravel() / f.scales[y]
    for k, graphs in groups.items():
        u = roles[k]
        for pair, (a, b) in enumerate(RATE_PAIRS):
            columns = signals(u, a, b)
            x = np.column_stack([_stack(f, (y,), {y: v}) for v in columns.values()])
            distinct = {}
            ids, mask, jobs = [], [], []
            for i in graphs:
                p = assigned[i]
                keep = [t in keys(p["source"]) for t in columns]
                for s, share in enumerate(SHARES):
                    key = p["transport"], p["exchange"], share
                    if key not in distinct:
                        distinct[key] = truth - _stack(
                            f, (y,), {y: offset(p, u, a, b, share)}
                        )
                    jobs.append((i, pair * len(SHARES) + s))
                    ids.append(key)
                    mask.append(keep)
            numbers = {v: t for t, v in enumerate(distinct)}
            rss = work.block(
                x,
                np.column_stack(list(distinct.values())),
                mask,
                [numbers[t] for t in ids],
            )
            work.jobs.extend(
                Job(i, j, _score(r, f)) for (i, j), r in zip(jobs, rss, strict=True)
            )
    return work


def _paths(program: grammar.Program, f: Fold) -> Work:
    """Lower-bound targets with known drivers. Downstream loss can be zero."""
    order, ports = grammar.path_layout(f.task)
    grid = selection.solver(f)
    work = Work(lambda j: grid(program.bank[j.graph].choice))
    scores = np.zeros((len(RATES), len(program.bank)))
    for y in order:
        drivers = [x for x, s, _ in ports if s == y]
        if any(x not in f.signals for x in drivers):
            continue
        masks = []
        for h in program.bank:
            mask = [True]
            for x in drivers:
                opt = h.choice.get(f"{x}/{y}", "both")
                mask.extend([opt in ("direct", "both"), opt in ("lag", "both")])
            masks.append(mask)
        rhs = (f.observed[y] - f.starts[y][f.fit]).reshape(-1, 1) / f.scales[y]
        for r, a in enumerate(RATES):
            cols = [f.lag("@constant", a)]
            for x in drivers:
                cols.extend([f.signals[x] - f.signals[x][:, :1], f.lag(x, a)])
            design = np.column_stack([v[f.fit, 1:].ravel() / f.scales[y] for v in cols])
            scores[r] += work.block(design, rhs, masks, [0] * len(program.bank))
    work.jobs = [Job(i, -1, _score(row, f)) for i, row in enumerate(scores.min(axis=0))]
    return work


def prepare(program: grammar.Program, f: Fold, *, screen: bool) -> Work:
    """Dispatch on operator types only. Unknown readouts get the zero bound."""
    if program.task != f.task or not program.bank:
        raise ValueError("Missing or inconsistent structure")
    if screen and not f.extra and f.project is None:
        for m in f.task.mechanisms:
            if isinstance(m, ft.Removal):
                return _removal(program, f, m)
            if isinstance(m, ft.Balance):
                return _balance(program, f, m)
            if not isinstance(m, ft.Path):
                break
        else:
            return _paths(program, f)
    grid = selection.solver(f)
    return Work(
        lambda job: grid(program.bank[job.graph].choice),
        [Job(i, -1, 0.0) for i in range(len(program.bank))],
    )
