"""Bind a deployed system to its public training schedules, without refitting.

Coordinates are in the original training normalization. Measured differential
states come first. In an algebraic readout every dynamic state is hidden.
The first nu signals can be perturbed. Preparation values are extra fixed ports.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from scripts.feedback_paths import graph, integrate
from scripts.process_evidence import coordinates
from scripts.route_replay import edges
from scripts.shape_screen import kernels


@dataclass(frozen=True)
class System:
    y: tuple[str, ...]
    u: tuple[str, ...]
    x: ca.SX
    signals: ca.SX
    rhs: ca.SX
    observation: ca.SX | None
    start: np.ndarray
    left: np.ndarray
    right: np.ndarray
    sizes: np.ndarray
    delta: np.ndarray
    fine: int

    @property
    def measured(self):
        return 0 if self.observation is not None else len(self.y)

    @property
    def sources(self):
        return self.y[: self.measured] + self.u

    @property
    def z(self):
        return self.x.numel() - self.measured

    @property
    def reset(self):
        return np.cumsum(np.r_[0, self.sizes[:-1]])

    def __post_init__(self):
        n, m = self.x.numel(), self.signals.numel()
        intervals = len(self.delta)
        if (
            n <= self.measured
            or not self.y
            or not self.u
            or m < len(self.u)
            or len(set(self.y + self.u)) != len(self.y + self.u)
            or self.x.shape != (n, 1)
            or self.signals.shape != (m, 1)
            or self.rhs.shape != (n, 1)
            or (
                self.observation is not None
                and self.observation.shape != (len(self.y), 1)
            )
            or len(self.sizes) == 0
            or not np.issubdtype(self.sizes.dtype, np.integer)
            or self.sizes.ndim != 1
            or np.any(self.sizes <= 0)
            or self.delta.ndim != 1
            or np.any(self.delta <= 0)
            or self.sizes.sum() != intervals
            or self.start.shape != (n, len(self.sizes))
            or self.left.shape != (m, intervals)
            or self.right.shape != (m, intervals)
            or type(self.fine) is not int
            or self.fine < 2
            or self.fine % 2
            or not all(
                np.isfinite(v).all()
                for v in (self.start, self.delta, self.left, self.right)
            )
        ):
            raise ValueError("Incompatible dynamic system, ports or time grid")
        normal = np.ones(intervals, dtype=bool)
        normal[self.reset] = False
        if not np.array_equal(
            self.left[:, normal], self.right[:, np.flatnonzero(normal) - 1]
        ):
            raise ValueError("Discontinuous reference schedule")


def fitted(brief, mesh: integrate.Mesh, record: dict) -> System:
    """Use only the checked typed flow library or observation link."""
    spec, fit = record["option"], record["result"]
    if fit["issues"] or ("model" in spec) == ("readout" in spec):
        raise ValueError("Need one eligible typed model")
    theta = np.asarray(fit["theta"], dtype=float)
    grid = mesh.batch
    left, right = grid.left, grid.right
    if "model" in spec:
        model = graph.restore(brief, spec["model"])
        f = integrate.Field.build(brief, model)
        if theta.shape != (f.count,) or not np.isfinite(theta).all():
            raise ValueError("Invalid coefficient vector")
        x = ca.SX.sym("x", len(f.states))
        u = ca.SX.sym("u", len(f.supplied))
        rhs = f.rhs(x, u, theta)
        h = None
        starts = np.vstack((grid.initials, np.zeros((len(model.z), len(grid.sizes)))))
    else:
        law = coordinates.Link.restore(brief, spec["readout"])
        p = {k: float(v) for k, v in law.check(theta).items()}
        i = brief.u.index(law.source)
        x = ca.SX.sym("latent", 1)
        u = ca.SX.sym("ports", len(brief.u) + 2)
        y0 = grid.initials[0]
        if (law.link != "linear" and np.any(y0 <= 0)) or (
            law.link == "odds" and np.any(y0 >= law.maximum + p["margin"])
        ):
            raise ValueError("Invalid initial observation")
        # Do not differentiate the preparation on an input change after time zero.
        static = np.repeat(
            np.vstack((y0, left[i, grid.reset.astype(bool)])), grid.sizes, axis=1
        )
        left, right = np.vstack((left, static)), np.vstack((right, static))
        h = law.read(x, u[i], u[-2], u[-1], p, ca)
        rhs = law.rate(h, p)
        starts = np.zeros((1, len(grid.sizes)))
    return System(
        brief.y,
        brief.u,
        x,
        u,
        rhs,
        h,
        starts,
        left,
        right,
        grid.sizes,
        grid.delta,
        integrate.FINE,
    )


def inherited(brief, data, packet: dict, rows: list[dict]) -> System:
    """Convert the legacy smooth ODE to the same positive units and role order."""
    req = [integrate.inputs(row) for row in rows]
    if packet["kind"] != "equation" or any(e["fallback"] for e in packet["events"]):
        raise ValueError("Parent does not have a single deployed equation")
    model = packet["record"]
    law = kernels.load(model, req)
    symbols, raw, keys, _ = edges._symbols(law)
    if not edges._smooth(symbols, raw):
        raise ValueError("Nondifferentiable parent")
    n = raw.numel()
    labels = [packet["names"].get(k, k) for k in keys]
    measured = [brief.keys[k] for k in brief.y]
    ports = [brief.keys[k] for k in brief.u]
    if (
        not set(measured) <= set(labels[:n])
        or set(ports) != set(labels[n:])
        or [packet["names"][k] for k in law.targets] != measured
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Could not bind all legacy states and signals")
    hidden = [name for name in labels[:n] if name not in measured]
    order = measured + hidden + ports
    indices = [labels.index(name) for name in order[:n]]
    scale = data.info["scale"]
    units = [1.0 if name in hidden else scale[name] for name in order]
    x = ca.SX.sym("x", n)
    u = ca.SX.sym("ports", len(ports))
    v = ca.vertcat(x, u) * ca.DM(units)
    rhs = ca.substitute(raw, symbols, v[[order.index(k) for k in labels]])
    rhs = rhs[indices] * data.info["duration"] / ca.DM(units[:n])
    batch = data.mesh.batch
    starts = np.column_stack([s.start[indices] for s in law.schedules])
    starts = starts / np.asarray(units[:n])[:, None]
    if not np.allclose(starts[: len(measured)], batch.initials, rtol=1e-12, atol=1e-14):
        raise ValueError("Changed parent initials")
    fine = edges.resolution(model, req, packet["predicted"])
    return System(
        brief.y,
        brief.u,
        x,
        u,
        rhs,
        None,
        starts,
        batch.left,
        batch.right,
        batch.sizes,
        batch.delta,
        fine,
    )
