"""Shared-process starts by eliminating a linearly entering hidden stock."""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import nnls

from scripts.feedback_paths import fit, graph, integrate
from scripts.feedback_paths.public import Brief
from scripts.joint_construction.compose import term

from .balance import Windows


def exposure(dt, reset, sink, leak, level):
    """Integrate linear stock trajectories for three unit source vectors.

    On an interval of length h with measured output held at midpoint m,
    z' = replenishment + feedback*m - (leak + sink(m))*z. Decompose
    the integral sink*z into contributions from the two source strengths
    and the common unknown initial stock, with exact interval transitions.
    """
    rate = leak + sink
    if np.any(rate < 0) or not reset[0]:
        raise ValueError("Need a nonnegative rate and an event start")
    decay = np.exp(-rate * dt)
    phi = np.divide(-np.expm1(-rate * dt), rate, out=dt.copy(), where=rate != 0)
    psi = np.divide(dt - phi, rate, out=0.5 * dt**2, where=rate * dt > 1.0e-7)
    supply = np.column_stack([np.ones_like(dt), level, np.zeros_like(dt)])
    system = np.ones((2, dt.size))
    system[1, :-1] = -decay[:-1] * (~reset[1:])
    rhs = np.roll(phi[:, None] * supply, 1, axis=0)
    rhs[reset] = [0.0, 0.0, 1.0]
    initial = solve_banded((1, 0), system, rhs, check_finite=False)
    return sink[:, None] * (phi[:, None] * initial + psi[:, None] * supply)


def shared(
    y: str, z: str, drivers: tuple[str, ...], form: str, power: bool, replenished: bool
) -> graph.Model:
    """A common signed process and optional stock production by the output."""
    factors = (y, y, z) if power else (y, z)
    flows = [
        term("-" + y, *factors, also="-" + z, shape=form),
        *(term("+" + y, u) for u in drivers),
        term("-" + y, y),
        term("+" + z),
        term("-" + z, z),
    ]
    if replenished:
        flows.append(term("+" + z, y))
    return graph.Model(("stock",), tuple(flows))


def activation(y):
    positive = y[y > 0]
    if not len(positive):
        return
    lo, hi = np.quantile(positive, [0.01, 0.99])
    widths = np.geomspace(max(0.005, 0.25 * lo), max(0.01, 1.5 * hi), 6)
    yield "level", 1.0, False
    yield "level", 1.0, True
    for op, power in (
        ("sat", False),
        ("hill", False),
        ("inhibit", True),
        ("tanh", False),
        ("log", False),
    ):
        for s in widths:
            yield op, float(s), power


def generate(b: Brief, d: integrate.Data, target: str, drivers: tuple[str, ...]):
    """Grid only for nomination. All selected coefficients are fitted continuously."""
    if (
        b.y != (target,)
        or not drivers
        or not set(drivers) <= set(b.u)
        or d.mesh.domains[0] == "unspecified"
    ):
        return [], 0
    batch = d.mesh.batch
    m = 0.5 * (d.prior[0] + d.reference[0])
    u = 0.5 * (batch.left + batch.right)
    sources = [u[b.u.index(s)] for s in drivers]
    if np.min(sources) < 0:
        return [], 0
    win = Windows.build(batch.sizes)
    w = 1 / np.sqrt(win.steps)
    lhs = win.increment(d.prior[0], d.reference[0]) * w
    raw = [win.sum(v * batch.delta) * w for v in (*sources, -m)]
    records = {}
    grid = np.geomspace(0.02, min(50.0, 4.0 / batch.delta.max()), 6)
    tried = 0
    for op, width, power in activation(m):
        factor = integrate.shape(op, m, width, np) * (m if power else 1.0)
        for k, leak in product(grid, repeat=2):
            edges = exposure(batch.delta, batch.reset.astype(bool), k * factor, leak, m)
            constant, feedback, initial = [-w * win.sum(v) for v in edges.T]
            for extra in (False, True):
                tried += 1
                matrix = np.column_stack(
                    [*raw, constant, initial, *([feedback] if extra else [])]
                )
                try:
                    solution, error = nnls(matrix, lhs)
                except RuntimeError:
                    continue
                values = [k, *solution[: len(drivers) + 2], leak]
                if extra:
                    values.append(solution[-1])
                if op != "level":
                    values.append(width)
                values.append(solution[len(drivers) + 2])
                structure = op, power, extra
                if structure not in records or error < records[structure][0]:
                    records[structure] = float(error), values
    ranked = []
    for (op, power, extra), (error, p) in records.items():
        model = shared(target, "z1", drivers, op, power, extra)
        try:
            field = integrate.Field.build(b, model)
        except ValueError:
            continue
        _, low, high = fit.initialize(field, d, 0)
        ranked.append((error, model, np.clip(p, low, high).tolist()))
    return sorted(ranked, key=lambda v: (v[0], v[1].cost, v[1].key)), tried
