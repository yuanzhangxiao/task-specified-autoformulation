"""Propagate infinitesimal equation changes through a whole coupled graph.

The interface accepts an input-only schedule, an initial vector and a
trusted symbolic rate/observation map. No target sequence is an argument.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .probes import directions


class UndefinedTangent(ArithmeticError):
    """Nonfinite formal derivative even though the simulated curve is finite."""


@dataclass(frozen=True)
class Schedule:
    start: np.ndarray
    signals: np.ndarray  # one row per time, including the start
    dt: np.ndarray


@dataclass(frozen=True)
class Port:
    """One perturbation, potentially tied across several equations."""

    name: str
    sources: tuple[str, ...]
    equations: tuple[str, ...]
    mode: str = "additive"


@dataclass
class Law:
    """core(x,u,p,e) returns derivatives, observations and candidate coordinates."""

    core: Any
    levels: list[str]
    targets: list[str]
    ports: list[Port]
    point: np.ndarray
    free: list[int]
    schedules: list[Schedule]

    def __post_init__(self):
        n, m, d, a = [self.core.size1_in(i) for i in range(4)]
        if (
            self.core.size1_out(0) != n
            or self.core.size1_out(1) != len(self.targets)
            or self.core.size1_out(2) != len(self.levels)
            or d != len(self.point)
            or len(set(self.levels)) != len(self.levels)
            or len(set(self.targets)) != len(self.targets)
            or a != len(self.ports)
            or len({s.name for s in self.ports}) != a
            or not np.isfinite(self.point).all()
            or len(set(self.free)) != len(self.free)
            or not set(self.free) <= set(range(d))
            or not self.schedules
        ):
            raise ValueError("Invalid law dimensions or coordinates")
        for port in self.ports:
            if not set(port.sources) <= set(self.levels) or not port.equations:
                raise ValueError("Unbound change")
        for q in self.schedules:
            if (
                q.start.shape != (n,)
                or q.signals.shape != (len(q.dt) + 1, m)
                or q.dt.ndim != 1
                or not q.dt.size
                or not np.all(q.dt > 0)
                or not all(np.isfinite(a).all() for a in (q.dt, q.signals, q.start))
            ):
                raise ValueError("Invalid schedule")


def slots(law: Law, levels: list[np.ndarray]) -> dict[str, tuple[float, float]]:
    """Freeze the same centers and ranges at every candidate location."""
    values = np.vstack(levels)
    mean = np.median(np.vstack([v[0] for v in levels]), axis=0)
    extent = np.max(abs(values - mean), axis=0)
    return {
        k: (float(m), float(s))
        for k, m, s in zip(law.levels, mean, extent, strict=True)
        if 1e-10 < s < 1e12 and abs(m) < 1e12
    }


def _field(law: Law, port: int | None, scales: dict):
    """At zero amplitude, evaluating a probe at current state uses no future data."""
    import casadi as ca

    core = law.core
    x, u = [ca.SX.sym(k, core.size1_in(i)) for i, k in enumerate(("x", "u"))]
    p = ca.SX(law.point)
    e = ca.SX.zeros(len(law.ports))
    _, _, args = core(x, u, p, e)
    first = 0
    if port is None:
        a = ca.SX.sym("offset", len(law.free))
        if law.free:
            p[law.free] += a
    else:
        phi = []
        for k in law.ports[port].sources:
            if k in scales:
                m, s = scales[k]
                phi.append(ca.tanh((args[law.levels.index(k)] - m) / s))
        if not phi:
            raise ValueError("No varying driver")
        start, flexible = directions(phi, ca.fabs)
        first = len(start)
        basis = ca.vertcat(*start, *flexible)
        a = ca.SX.sym("coefficient", basis.numel())
        e[port] = ca.dot(a, basis)
    f, y, _ = core(x, u, p, e)
    return ca.Function("amended", [x, u, a], [f, y, args]), first


def _compile(field, derivatives: bool):
    """Differentiate the discrete RK4 step at zero, including coupled feedback."""
    import casadi as ca

    n, m, size = [field.size1_in(i) for i in range(3)]
    count = size if derivatives else 0
    state = ca.SX.sym("state", n * (count + 1))
    new = ca.SX.sym("start", n)
    initial = ca.SX.sym("reset")
    x = ca.SX.sym("x", n)
    a = ca.SX.sym("a", size)
    left = ca.SX.sym("left", m)
    right = ca.SX.sym("right", m)
    h = ca.SX.sym("h")
    middle = (left + right) / 2
    k1 = field(x, left, a)[0]
    k2 = field(x + h * k1 / 2, middle, a)[0]
    k3 = field(x + h * k2 / 2, middle, a)[0]
    k4 = field(x + h * k3, right, a)[0]
    end = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    obs, coords = field(x, right, a)[1:]

    def augmented(z, s):
        if derivatives:
            change = ca.reshape(s[n:], n, size)
            jac = ca.jacobian(z, x) @ change + ca.jacobian(z, a)
            z = ca.vertcat(z, ca.vec(jac))
            z = ca.substitute(z, a, ca.SX.zeros(size))
        return ca.substitute(z, x, s[:n])

    start = ca.if_else(initial, ca.vertcat(new, ca.SX.zeros(n * count)), state)
    result = augmented(end, start)
    # Output evaluated at the right knot of each integration step.
    data = augmented(obs, result)
    v = ca.substitute(coords, x, result[:n]) if not derivatives else ca.SX.zeros(0)
    inputs = [state, new, initial, h, left, right]
    if not derivatives:
        inputs.append(a)
    return ca.Function("advance", inputs, [result, ca.vertcat(data, v)])


def _mesh(law: Law, parts: int):
    if type(parts) is not int or not 1 <= parts <= 64:
        raise ValueError("Invalid integration resolution")
    records = []
    sizes = []
    for s in law.schedules:
        # Include a zero length starting step for full readout verification.
        t = np.repeat(np.arange(len(s.dt)), parts)
        fraction = np.tile(np.arange(1, parts + 1) / parts, len(s.dt))
        v = s.signals[t] + fraction[:, None] * np.diff(s.signals, axis=0)[t]
        u = np.vstack([s.signals[0], v])
        k = len(u)
        records.append(
            (
                np.broadcast_to(s.start, (k, len(s.start))),
                (np.arange(k) == 0)[:, None],
                np.r_[0.0, np.repeat(s.dt / parts, parts)][:, None],
                np.vstack([u[0], u[:-1]]),
                u,
            )
        )
        sizes.append(len(s.signals))
    return [np.vstack(c).T for c in zip(*records, strict=True)], sizes


def simulate(
    law: Law,
    parts: int,
    port: int | None = None,
    scales: dict | None = None,
    *,
    theta: np.ndarray | None = None,
):
    """Return knot-level responses or a separate nonlinear check at fixed theta."""
    field, cut = _field(law, port, scales or {})
    derivatives = theta is None
    step = _compile(field, derivatives)
    schedule, sizes = _mesh(law, parts)
    n = schedule[0].shape[1]
    # Bound memory independently of the number of substeps. Do not keep
    # unobserved state Jacobians after advancing each block.
    import casadi as ca

    size = field.size1_in(2)
    if not derivatives and (theta.shape != (size,) or not np.isfinite(theta).all()):
        raise ValueError("Wrong perturbation dimension")
    length = min(n, 512)
    start = ca.MX.sym("init", step.size1_in(0))
    inputs = [ca.MX.sym(f"arg{i}", v.shape[0], length) for i, v in enumerate(schedule)]
    if not derivatives:
        inputs.append(ca.MX.sym("theta", size))
    end, raw = step.mapaccum(length)(start, *inputs)
    fn = ca.Function(
        "block", [start, *inputs], [ca.densify(end[:, -1]), ca.densify(raw)]
    )
    buf, run = fn.buffer()
    state = np.zeros(step.size1_in(0))
    last = np.empty_like(state)
    values = np.empty((length, raw.size1()))
    buf.set_arg(0, memoryview(state))
    buf.set_res(0, memoryview(last))
    buf.set_res(1, memoryview(values.ravel()))
    if not derivatives:
        theta = np.ascontiguousarray(theta, dtype=float)
        buf.set_arg(len(inputs), memoryview(theta))
    data = [np.zeros((length, v.shape[0])) for v in schedule]
    for i, v in enumerate(data):
        buf.set_arg(i + 1, memoryview(v.ravel()))
    mask = np.zeros(n, dtype=bool)
    pos = 0
    for k in sizes:
        stop = pos + parts * (k - 1) + 1
        mask[pos:stop:parts] = True
        pos = stop
    chunks = []
    for i in range(0, n, length):
        k = min(length, n - i)
        for v, source in zip(data, schedule, strict=True):
            v[:k] = source[:, i : i + k].T
        run()
        state[:] = last
        chunks.append(values[:k][mask[i : i + k]])
    vals = np.vstack(chunks)
    if not np.isfinite(vals).all():
        if derivatives and np.isfinite(vals[:, : len(law.targets)]).all():
            raise UndefinedTangent("Nonfinite formal response derivative")
        raise ArithmeticError("Nonfinite response")
    events = np.split(vals, np.cumsum(sizes)[:-1])
    ny = len(law.targets)
    data = [x[:, :ny].copy() for x in events]
    if derivatives:
        values = [
            x[:, ny:].reshape(len(x), size, ny).transpose(0, 2, 1) for x in events
        ]
    else:
        values = [x[:, ny:] for x in events]
    return data, values, cut


def _differences(law: Law, parts: int, port: int | None, scales: dict):
    """Check two central differences and both sides of the complete forecast."""
    field, cut = _field(law, port, scales)
    zero = np.zeros(field.size1_in(2))

    def knot_values(a):
        return simulate(law, parts, port, scales, theta=a)[0]

    curves = knot_values(zero)
    base = np.vstack(curves)
    columns = []
    worst = 0.0
    # Compare columns output by output. A large derivative of one target
    # should never mask a one-sided discontinuity in another target.
    for i in range(len(zero)):
        magnitude = abs(law.point[law.free[i]]) if port is None else 0.0
        h = 1e-5 * max(1.0, magnitude)
        step = zero.copy()
        step[i] = h

        def slopes(scale, step=step, h=h):
            up = (np.vstack(knot_values(step * scale)) - base) / (h * scale)
            down = (base - np.vstack(knot_values(-step * scale))) / (h * scale)
            return (up + down) / 2, up - down

        coarse, left = slopes(1.0)
        fine, right = slopes(0.5)
        denom = np.maximum(1.0, np.max(abs(fine), axis=0))
        discrepancy = np.maximum(abs(coarse - fine), np.maximum(abs(left), abs(right)))
        relative = float(np.max(discrepancy / denom))
        if not np.isfinite(relative) or relative > 1e-3:
            raise ArithmeticError("Full-forecast differences disagree")
        worst = max(worst, relative)
        columns.append(fine)
    values = np.stack(columns, axis=-1)
    sizes = np.cumsum([len(x) for x in curves])
    return (
        curves,
        np.split(values, sizes[:-1]),
        cut,
        {"method": "two_step_differences", "max_scaled_disagreement": worst},
    )


def sensitivities(law: Law, parts: int, port: int | None = None, scales=None):
    """If the component derivative is singular, check the entire response."""
    try:
        return (*simulate(law, parts, port, scales), {"method": "chain_rule"})
    except UndefinedTangent:
        return _differences(law, parts, port, scales or {})
