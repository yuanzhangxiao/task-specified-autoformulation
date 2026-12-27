"""Matched state interventions for an ODE with explicit or algebraic outputs."""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from scripts.feedback_paths import integrate
from scripts.graph_release.flow_solve import _step
from scripts.mechanism_effects import measure
from scripts.mechanism_effects.system import System

from . import actors, clamp


@dataclass(frozen=True)
class Field:
    """The readout has the same supplied ports as the vector field."""

    system: System
    mesh: integrate.Mesh
    states: tuple[str, ...]
    positive: tuple[int, ...]
    offsets: np.ndarray

    @classmethod
    def bind(
        cls, system: System, mesh: integrate.Mesh, r: actors.Realization, offsets=None
    ):
        states = (*system.y[: system.measured], *r.profile.latent)
        if (
            system.y != r.outputs
            or (system.observation is None) != (r.endpoint == "rate")
            or len(states) != system.x.numel()
            or not np.array_equal(system.sizes, mesh.batch.sizes)
            or not np.array_equal(system.delta, mesh.batch.delta)
        ):
            raise ValueError("Incompatible realization")
        nz = (
            np.zeros(len(states))
            if offsets is None
            else np.asarray(offsets, dtype=float)
        )
        if nz.shape != (len(states),) or not np.isfinite(nz).all():
            raise ValueError("Wrong hidden offsets")
        nonnegative = tuple(i for i, k in enumerate(states) if k in r.safe)
        return cls(system, mesh, states, nonnegative, nz)


@dataclass(frozen=True)
class Paths:
    """At all observed times use physical output units."""

    values: np.ndarray
    issues: tuple[str, ...]


@dataclass(frozen=True)
class Check:
    paths: Paths
    error: np.ndarray
    steps: int


def kernels(f: Field, participants: tuple[str, ...]):
    """One control, one intervention, one clamp per mobile coordinate."""
    s = f.system
    if len(set(participants)) != len(participants) or not participants:
        raise ValueError("Unknown or repeated clamp participant")
    positions = [f.states.index(a) for a in participants]
    h = s.observation if s.observation is not None else s.x[: s.measured]
    base = ca.Function("field", [s.x, s.signals], [s.rhs])
    read = ca.Function("read", [s.x, s.signals], [h])
    xs = [ca.SX.sym(f"state{k}", s.x.numel()) for k in range(2 + len(positions))]
    a, b = [ca.SX.sym(n, s.signals.numel()) for n in ["c", "u"]]
    rates = [base(xs[0], a), base(xs[1], b)]
    for j, i in enumerate(positions, 2):
        dx = base(xs[j], b)
        dx[i] = rates[0][i]
        rates.append(dx)
    rhs = ca.Function(
        "paired",
        [ca.vertcat(*xs), ca.vertcat(a, b), ca.SX.sym("p")],
        [ca.vertcat(*rates)],
    )
    return rhs, read


def issues(f: Field, x: np.ndarray, y: np.ndarray) -> str:
    """Check dense observation and state domains for one pair and intervention."""
    z = x + f.offsets[:, None]
    if (
        not np.isfinite(z).all()
        or not np.isfinite(y).all()
        or max(np.max(abs(z)), np.max(abs(y))) > 1e6
    ):
        return "nonfinite_or_unbounded"
    if any(np.min(z[i]) < 0 for i in f.positive):
        return "outside_state_domain"
    for i, d in enumerate(f.mesh.domains):
        if (d == "positive" and np.min(y[i]) <= 0) or (
            d == "nonnegative" and np.min(y[i]) < 0
        ):
            return "outside_output_domain"
    return ""


def solve(
    f: Field, rhs, read, schedule: clamp.Schedule, target: str, steps: int
) -> list[Paths]:
    """Intervene on the dynamics and then evaluate the original observation law."""
    s = f.system
    n = s.x.numel()
    copies = rhs.size1_in(0) // n
    c, a = schedule.off, schedule.on
    size = len(a)
    first = np.zeros((n, size))
    resets = np.r_[0, schedule.cuts]
    on = [p.on for p in schedule.pairs]
    off = [p.off for p in schedule.pairs]
    if not np.array_equal(s.start[:, on], s.start[:, off]):
        raise ValueError("Intervention needs common initial states")
    first[:, resets] = s.start[:, on]
    u0 = np.vstack((s.left[:, c], s.left[:, a]))
    u1 = np.vstack((s.right[:, c], s.right[:, a]))
    reset = np.zeros((1, size))
    reset[0, resets] = 1
    run = _step(rhs, steps, False, False).mapaccum(size)
    with np.errstate(all="ignore"):
        _, trace = run(
            np.zeros(copies * n),
            np.tile(first, (copies, 1)),
            reset,
            s.delta[None, a],
            u0,
            u1,
            np.zeros((1, size)),
        )
        trace = np.asarray(trace).reshape((copies, n, -1))
        ys = []
        j = s.y.index(target)
        for k, values in enumerate(trace):
            if s.observation is None:
                y = values[: s.measured]
            else:
                idx = c if k == 0 else a
                left, right = s.left[:, idx], s.right[:, idx]
                grid = (
                    left[:, :, None]
                    + (right - left)[:, :, None] * (np.arange(1, steps + 1) / steps)
                ).reshape(len(left), -1)
                y = np.asarray(read(values, grid))
            ys.append(y)
        levels = np.array(ys)
    out = []
    for i, (x, y) in enumerate(
        zip(
            np.split(trace, schedule.cuts * steps, axis=2),
            np.split(levels, schedule.cuts * steps, axis=2),
            strict=True,
        )
    ):
        flags = tuple(issues(f, v, w) for v, w in zip(x, y, strict=True))
        t0 = np.full(copies, f.mesh.batch.initials[j, on[i]])
        matrix = np.column_stack((t0, y[:, j, steps - 1 :: steps])) * f.mesh.unit[j]
        out.append(Paths(matrix, flags))
    return out


def compare(
    old: Paths, high: Paths, unit: float, steps: int, reference: np.ndarray
) -> Check:
    """Protect a decision from both mesh variation and a changed registered curve."""
    n = high.values.shape[0]
    if old.values.shape != high.values.shape or reference.shape != (
        2,
        high.values.shape[1],
    ):
        raise ValueError("Unaligned observations")
    with np.errstate(all="ignore"):
        diff = np.max(abs(old.values - high.values), axis=1)
        delta = diff.copy()
        delta[:2] = np.maximum(
            delta[:2], np.max(abs(reference - high.values[:2]), axis=1)
        )
        scale = np.maximum(unit, np.max(abs(high.values), axis=1))
        issues = tuple(
            old.issues[j]
            or high.issues[j]
            or (
                "mesh_uncertain"
                if diff[j] > measure.MESH * scale[j]
                else "changed_response"
                if delta[j] > measure.MESH * scale[j]
                else ""
            )
            for j in range(n)
        )
    return Check(Paths(high.values, issues), 2 * delta + measure.FLOOR * unit, steps)


def simulate(
    f: Field,
    sch: clamp.Schedule,
    actors: tuple[str, ...],
    target: str,
    curves: np.ndarray,
) -> list[Check]:
    """Refine the joint intervention. An invalid event cannot invalidate its peers."""
    if target in actors:
        raise ValueError("Cannot hold the target to its own control")
    rhs, read = kernels(f, actors)
    unit = float(f.mesh.unit[f.system.y.index(target)])
    count = f.system.fine
    low = solve(f, rhs, read, sch, target, count)
    reference = [curves[[p.off, p.on], : p.end + 1] for p in sch.pairs]
    for r, v in zip(reference, low, strict=True):
        if not np.allclose(r, v.values[:2], rtol=1e-8, atol=1e-10 * max(1, unit)):
            raise ValueError("Mismatch to reference at the original resolution")
    while True:
        count *= 2
        high = solve(f, rhs, read, sch, target, count)
        checks = [
            compare(v, w, unit, count, r)
            for v, w, r in zip(low, high, reference, strict=True)
        ]
        if count >= measure.MAX_FACTOR * f.system.fine or all(
            "mesh_uncertain" not in c.paths.issues for c in checks
        ):
            return checks
        low = high
