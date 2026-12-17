"""Training-only domain checks inside intervals of linear forcing.

The scalar affine case checks all stationary points analytically. Coupled
systems and other equations get a finer numerical replay, never a claim of
continuous feasibility. No measured target is interpolated into a rollout.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.construction_parameter_audit import _affine, _NonAffine
from autoformalism.research.structural_span import Family
from autoformalism.search.topology_compatibility import CompleteTrajectory

# Match discovery_checks.replay for nonnegative quantities.
FLOOR = -1e-10
PARTS = 16


def _advance(state: float, drive: float, slope: float, rate: float, h: float) -> float:
    """Exact scalar flow for y' = drive + slope * t - rate * y at local time h."""
    x = rate * h
    if x < 1e-4:
        a = 1 + x * (-0.5 + x * (1 / 6 - x / 24))
        b = 0.5 + x * (-1 / 6 + x * (1 / 24 - x / 120))
    else:
        a = -math.expm1(-x) / x
        b = (1 - a) / x
    return math.exp(-x) * state + h * (a * drive + h * b * slope)


def _minimum(
    time: tuple, initial: float, drive: np.ndarray, rate: float
) -> tuple[float, float]:
    """Scan endpoints and the only possible negative-to-positive rate crossing."""
    best = (initial, time[0])
    state = initial
    for i, (left, right) in enumerate(pairwise(time)):
        dt = right - left
        u = float(drive[i])
        slope = (float(drive[i + 1]) - u) / dt
        d = u - rate * state
        if not math.isfinite(slope) or not math.isfinite(d):
            raise ArithmeticError("Nonfinite segment derivative")
        # y'(h) = d exp(-kh) + slope * (1-exp(-kh))/k.
        if d < 0 < slope:
            z = -rate * d / slope
            h = math.log1p(z) / rate if z else -d / slope
            if 0 < h < dt:
                low = _advance(state, u, slope, rate, h)
                if not math.isfinite(low):
                    raise ArithmeticError("Nonfinite stationary point")
                best = min(best, (low, left + h))
        state = _advance(state, u, slope, rate, dt)
        if not math.isfinite(state):
            raise ArithmeticError("Nonfinite affine trajectory")
        best = min(best, (state, right))
    return best


def _scalar(model: solver._Rollout, spec: dict, params: dict, target: str):
    """Require affine dependence only on this state and the supplied forcings."""
    graph = spec["graph"]
    if target not in model.states or set(graph["sources"][target]) - {
        target,
        *model.forcings,
    }:
        return None
    expr = RestrictedParser().parse(
        spec["formula"]["equations"][target], location=target
    )
    try:
        _affine(expr.tree.body, set(params))
    except _NonAffine:
        return None
    ca = model.ca
    y = ca.SX.sym("y")
    u = ca.SX.sym("u", len(model.forcings))
    env = params | {target: y} | dict(zip(model.forcings, ca.vertsplit(u), strict=True))
    rhs = ca.SX(_translate(ca, expr, env))
    # Differentiate the validated, guarded equation rather than simplifying it.
    rate = -float(ca.jacobian(rhs, y))
    if not math.isfinite(rate):
        raise ArithmeticError("Nonfinite decay coefficient")
    if rate < 0:
        return None
    return rate, ca.Function("drive", [u], [ca.substitute(rhs, y, 0.0)])


def _grid(time: tuple) -> np.ndarray:
    t = np.asarray(time)
    interior = np.linspace(t[:-1], t[1:], PARTS, endpoint=False).T
    grid = np.r_[interior.ravel(), t[-1]]
    if not np.all(np.diff(grid) > 0):
        raise ArithmeticError("Unresolved time subdivision")
    return grid


def _refined(model, args, time, grid, vector):
    """Subdivide piecewise linear forcing and preserve the actual initializer."""
    readings, inputs, _ = args
    u = np.asarray([np.interp(grid, time, v) for v in inputs]).reshape(
        len(inputs), len(grid)
    )
    record = model._flow(len(grid)), (readings, u, np.diff(grid)[None, :])
    return model.run([record], vector)[0]


def _sampled(grid, values):
    i = int(np.argmin(values))
    return float(values[i]), float(grid[i])


def _trace(model, spec, params, rows, domains, offsets, upstream) -> dict:
    vector = [params[k] for k in model.parameters]
    analytic = {name: _scalar(model, spec, params, name) for name in model.targets}
    worst = {}
    witnesses = []
    for row in rows:

        def record(
            name, kind, method, extremum, positive=False, event=row.trajectory_id
        ):
            low, t = extremum
            point = {
                "trajectory_id": event,
                "target": name,
                "kind": kind,
                "method": method,
                "time": t,
                "minimum": low,
            }
            key = (name, kind)
            if key not in worst or low < worst[key]["minimum"]:
                worst[key] = point
            if low < FLOOR or (positive and low <= 0):
                witnesses.append(point)

        _, args = model.record(row)
        initials = np.asarray(model.initialize(vector, args[0])).ravel()
        if not np.isfinite(initials).all():
            raise ArithmeticError("Nonfinite initialization")
        if any(v is None for v in analytic.values()) or offsets or upstream:
            grid = _grid(row.time)
            y, x = _refined(model, args, row.time, grid, vector)
            for name, aux in offsets.items():
                residual = y[model.targets.index(name)] - np.interp(
                    grid, row.time, row.auxiliaries[aux]
                )
                record(name, "contribution", "subdivision", _sampled(grid, residual))
            if upstream:
                record(
                    upstream,
                    "upstream",
                    "subdivision",
                    _sampled(grid, x[model.states.index(upstream)]),
                )
        for j, name in enumerate(model.targets):
            positive = domains[name] == "positive"
            if analytic[name] is None:
                record(name, "domain", "subdivision", _sampled(grid, y[j]), positive)
            else:
                rate, fn = analytic[name]
                initial = float(initials[model.states.index(name)])
                # Without external forcings the constant function returns one value.
                force = np.broadcast_to(
                    np.asarray(fn(args[1])).ravel(), (len(row.time),)
                )
                if not np.isfinite(force).all():
                    raise ArithmeticError("Nonfinite drive")
                low = _minimum(row.time, initial, force, rate)
                record(name, "domain", "affine", low, positive)
    return {
        "minimum": list(worst.values()),
        "witnesses": witnesses,
        "status": "failed" if witnesses else "passed",
        "reasons": sorted({f"{w['target']} interval {w['kind']}" for w in witnesses}),
    }


def audit(contract: dict, spec: dict, params: dict, train: list, steps: int) -> dict:
    """Audit a fixed parameter vector on fresh free rollouts of the training events."""
    rows = solver._rows(train, "train")
    solver.replay_grid(steps)
    names = sorted(contract["targets"])
    domains = contract["target_domains"]
    if (
        not names
        or set(names) != set(rows[0].targets)
        or any(domains.get(n) not in ("positive", "nonnegative") for n in names)
    ):
        raise ValueError("Expected supported training target domains")
    # Require acyclic initialization using shared parameters or public readings.
    Family(spec, names)
    evidence = spec.get("evidence", {})
    offsets = evidence.get("offsets", {})
    transfer = evidence.get("transfer")
    substeps = max(2, 2 * steps // PARTS)
    model = solver._Rollout(spec["graph"], spec["formula"], names, substeps)
    if set(params) != set(model.parameters) or not all(
        math.isfinite(v) for v in params.values()
    ):
        raise ValueError("Invalid replay parameters")
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            result = _trace(
                model,
                spec,
                params,
                rows,
                domains,
                offsets,
                transfer[0] if transfer else None,
            )
    except (ArithmeticError, RuntimeError):
        result = {
            "status": "unresolved",
            "reasons": ["interval replay failed"],
            "minimum": [],
            "witnesses": [],
        }
    return result | {"parts": PARTS, "substeps_per_part": substeps}


def guard_rows(rows: list, report: dict) -> tuple[CompleteTrajectory, ...]:
    """Add domain-only grids at witnessed minima without any target interpolation."""
    rows = solver._rows(rows, "train")
    by_id = {row.trajectory_id: row for row in rows}
    cuts = {}
    for witness in report["witnesses"]:
        key = witness["trajectory_id"]
        t = witness["time"]
        if key not in by_id or not by_id[key].time[0] <= t <= by_id[key].time[-1]:
            raise ValueError("Witness outside training events")
        times = by_id[key].time
        right = min(len(times) - 1, max(1, int(np.searchsorted(times, t))))
        local = np.linspace(times[right - 1], times[right], PARTS + 1)
        cuts.setdefault(key, set()).update([t, *local])
    extra = []
    for key in sorted(cuts):
        row = by_id[key]
        grid = tuple(sorted(cuts[key].union(row.time)))

        def refined(group, grid=grid, time=row.time):
            return {name: tuple(np.interp(grid, time, v)) for name, v in group.items()}

        extra.append(
            CompleteTrajectory(
                trajectory_id=key,
                time=grid,
                inputs=refined(row.inputs),
                auxiliaries=refined(row.auxiliaries),
                covariates=row.covariates,
                targets={n: (y[0],) * len(grid) for n, y in row.targets.items()},
            )
        )
    return tuple(extra)
