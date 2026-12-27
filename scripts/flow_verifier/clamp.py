"""Compare a fitted response with the same response holding one state to control.

The control and counterfactual run in the same RK stages. No interpolated hidden
state, post-change measurement or fitted initial condition enters the clamp.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from scripts.feedback_paths import integrate
from scripts.graph_release import flow_solve
from scripts.independent_verifier import measurement
from scripts.mechanism_effects import measure


@dataclass(frozen=True)
class Schedule:
    """Paired histories up to the last sample of each maintained step."""

    pairs: tuple[measurement.Pair, ...]
    on: np.ndarray
    off: np.ndarray
    cuts: np.ndarray

    @classmethod
    def prepare(cls, mesh: integrate.Mesh, pairs) -> Schedule:
        b = mesh.batch
        end = np.cumsum(b.sizes)
        begin = end - b.sizes
        if not pairs:
            raise ValueError("Missing matched interventions")
        on, off = [], []
        for p in pairs:
            if (
                p.on == p.off
                or min(p.on, p.off) < 0
                or max(p.on, p.off) >= len(end)
                or not 1 <= p.end <= min(b.sizes[p.on], b.sizes[p.off])
                or not np.array_equal(b.initials[:, p.on], b.initials[:, p.off])
            ):
                raise ValueError("Mismatched clamp starts or clocks")
            on.append(begin[p.on] + np.arange(p.end))
            off.append(begin[p.off] + np.arange(p.end))
        a, c = np.concatenate(on), np.concatenate(off)
        if not np.array_equal(b.delta[a], b.delta[c]):
            raise ValueError("Mismatched step clocks")
        return cls(tuple(pairs), a, c, np.cumsum([p.end for p in pairs])[:-1])


def rate(field: integrate.Field, indices: list[int]) -> ca.Function:
    """Integrate control, ordinary step, and each single-actor intervention."""
    n = len(field.states)
    d = len(field.supplied)
    if len(indices) != len(set(indices)) or not set(indices) <= set(range(n)):
        raise ValueError("Invalid intervention coordinate")
    x = ca.SX.sym("stack", (len(indices) + 2) * n)
    u = ca.SX.sym("schedules", 2 * d)
    p = ca.SX.sym("common", field.count)
    control = field.rhs(x[:n], u[:d], p)
    rates = [control, field.rhs(x[n : 2 * n], u[d:], p)]
    for j, i in enumerate(indices, 2):
        # With matched starts, this keeps x^blocked_i = x^control_i,
        # including the fitted offset of a hidden state.
        dx = field.rhs(x[j * n : (j + 1) * n], u[d:], p)
        dx[i] = control[i]
        rates.append(dx)
    return ca.Function("paired", [x, u, p], [ca.vertcat(*rates)])


def solve(field, mesh, p, schedule, rhs, steps, target):
    """Withhold an individual clamp that leaves a declared domain."""
    n = len(field.states)
    k = rhs.size1_in(0) // n
    b = mesh.batch
    a, c = schedule.on, schedule.off
    initial = b.args(n)[0][:, a]
    kernel = flow_solve._step(rhs, steps, False, False).mapaccum(len(a))
    with np.errstate(all="ignore"):
        states, trace = kernel(
            np.zeros(k * n),
            np.tile(initial, (k, 1)),
            b.reset[None, a],
            b.delta[None, a],
            np.vstack((b.left[:, c], b.left[:, a])),
            np.vstack((b.right[:, c], b.right[:, a])),
            np.broadcast_to(p[:, None], (field.count, len(a))),
        )
        trace = np.asarray(trace).reshape(k, n, -1)
        failures = [
            bool(integrate.domain_errors(field, mesh, part, p)) for part in trace
        ]
        y = np.asarray(states)[target::n] * mesh.unit[target]
    return y, failures


@dataclass(frozen=True)
class Responses:
    """Columns run over matched responses, including a shared measured start."""

    actors: tuple[str, ...]
    held: list[np.ndarray]
    error: np.ndarray
    valid: tuple[bool, ...]
    steps: int


def simulate(
    f: integrate.Field,
    mesh: integrate.Mesh,
    theta,
    s: Schedule,
    actors: tuple[str, ...],
    target: str,
) -> Responses:
    """Use the existing mesh refinement and floor in normalized output units."""
    j = f.states.index(target)
    if j >= len(mesh.unit) or target in actors or not actors:
        raise ValueError("Invalid target or mediator")
    p = np.asarray(theta, float)
    if p.shape != (f.count,) or not np.isfinite(p).all():
        raise ValueError("Invalid gains")
    rhs = rate(f, [f.states.index(a) for a in actors])
    steps = integrate.FINE
    y, bad = solve(f, mesh, p, s, rhs, steps, j)
    while True:
        old = y
        steps *= 2
        y, failed = solve(f, mesh, p, s, rhs, steps, j)
        bad = [a or b for a, b in zip(bad, failed, strict=True)]
        with np.errstate(all="ignore"):
            error = np.max(abs(old - y), axis=1)
            norm = error / np.maximum(mesh.unit[j], np.max(abs(y), axis=1))
        if steps >= measure.MAX_FACTOR * integrate.FINE or all(
            a or v <= measure.MESH for a, v in zip(bad, norm, strict=True)
        ):
            break
    valid = tuple(
        bool(not a and v <= measure.MESH) for a, v in zip(bad, norm, strict=True)
    )
    held = []
    for pair, part in zip(s.pairs, np.split(y, s.cuts, axis=1), strict=True):
        start = mesh.batch.initials[j, pair.on] * mesh.unit[j]
        held.append(np.column_stack((np.full(len(part), start), part)))
    return Responses(
        actors, held, 2 * error + measure.FLOOR * mesh.unit[j], valid, steps
    )


def witness(
    y: np.ndarray, pair: measurement.Pair, error: np.ndarray, sign: int
) -> dict:
    """Require a resolved effect at the end and a growing opposing contribution.

    Rows are control, fitted step and clamped step. Compare them at the same
    fitted peak in the contrast and at the final common sample on the plateau.
    """
    if len(pair.held) < 2 or not sign:
        return {"pass": False, "reason": "uncertain_measurement"}
    if sign not in (-1, 1) or y.shape != (3, pair.end + 1) or error.shape != (3,):
        raise ValueError("Invalid clamp comparison")
    if not np.isfinite(y).all() or not np.isfinite(error).all() or min(error) < 0:
        raise ValueError("Invalid clamp error")
    base = pair.prefix[-1]
    v = y[:, list(pair.held)] - y[:, base, None]
    raw = measurement.direction(v[1], 2 * error[1])
    response = v[1] - v[0]
    contrast = measurement.direction(response, 2 * (error[0] + error[1]))
    if (raw, contrast) != (sign, sign):
        return {
            "pass": False,
            "reason": "opposite"
            if raw == contrast == -sign
            else "no_clear_fitted_return",
        }
    a = sign * (v[2] - v[1])
    peak = int(np.argmax(sign * response))
    tail = float(a[-1])
    increase = float(tail - a[peak])
    closer = float(abs(v[2, -1] - v[0, -1]) - abs(response[-1]))
    absolute = float(abs(v[2, -1]) - abs(v[1, -1]))
    delta = 2 * (error[1] + error[2])
    # A change from peak to end cancels the shared pre-step value.
    hit = (
        tail > delta
        and increase > delta
        and absolute > delta
        and closer > delta + 4 * error[0]
    )
    return {
        "pass": bool(hit),
        "reason": "opposes" if hit else "insufficient_counteraction",
        "peak": pair.held[peak],
        "end": pair.held[-1],
        "opposition": tail,
        "growth": increase,
        "benefit": closer,
        "absolute_benefit": absolute,
        "tolerance": float(delta),
        "adjusted_tolerance": float(delta + 4 * error[0]),
    }
