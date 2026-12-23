"""Inspect a frozen scalar feedback ODE and replay its numerical stages.

Use only compiled mathematical functions. Require a block of hidden
coordinates independent of the last coordinate and its initial value.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from .response import Readout, cycle_bound, rk4_weights


def _terms(expr, factor=1.0):
    """Decompose a short affine combination, keeping every activation intact."""
    if expr.is_op(ca.OP_ADD) or expr.is_op(ca.OP_SUB):
        yield from _terms(expr.dep(0), factor)
        sign = -1 if expr.is_op(ca.OP_SUB) else 1
        yield from _terms(expr.dep(1), sign * factor)
    elif expr.is_op(ca.OP_NEG):
        yield from _terms(expr.dep(0), -factor)
    elif expr.is_op(ca.OP_TWICE):
        yield from _terms(expr.dep(0), 2 * factor)
    elif expr.is_op(ca.OP_MUL) and expr.dep(0).is_constant():
        yield from _terms(expr.dep(1), factor * float(expr.dep(0)))
    elif expr.is_op(ca.OP_MUL) and expr.dep(1).is_constant():
        yield from _terms(expr.dep(0), factor * float(expr.dep(1)))
    else:
        yield expr, factor


def _affine(expr, symbols) -> tuple[float, np.ndarray]:
    jac = ca.jacobian(expr, symbols)
    origin = ca.substitute(expr, symbols, ca.SX.zeros(symbols.numel()))
    if not jac.is_constant() or not origin.is_constant():
        raise ValueError("Expected an affine function of just the declared states")
    return float(origin), ca.DM(jac).full().ravel()


def extract(x, rates, output, clock: float) -> Readout:
    """Recover coefficients and check that the output cannot drive hidden states."""
    if x.numel() < 2 or not np.isfinite(clock) or clock <= 0 or output.numel() != 1:
        raise ValueError("Need one scalar output and at least one internal state")
    if rates.shape != x.shape or ca.depends_on(rates[:-1], x[-1]):
        raise ValueError("Hidden dynamics depend on the output or have wrong shape")
    offset, weights = _affine(output, x)
    if np.any(weights[:-1]) or weights[-1] == 0:
        raise ValueError("Output is not an affine transform of one final state")
    linear, bias = 0.0, 0.0
    activation = []
    for expr, factor in _terms(rates[-1]):
        if ca.is_equal(expr, x[-1]):
            linear += factor
        elif expr.is_constant():
            bias += factor * float(expr)
        elif expr.is_op(ca.OP_TANH):
            activation.append((expr.dep(0), factor))
        else:
            raise ValueError("Unsupported output rate")
    if len(activation) != 1:
        raise ValueError("Expected one hyperbolic tangent")
    arg, gain = activation[0]
    intercept, slopes = _affine(arg, x[:-1])
    decay = -linear * clock
    scale = float(weights[-1]) * clock
    return Readout(
        decay,
        scale * bias + offset * decay,
        scale * gain,
        intercept,
        tuple(slopes.tolist()),
    )


@dataclass(frozen=True)
class Trace:
    """Raw internal states at knots and the hidden coordinates of all four stages."""

    states: np.ndarray
    stages: np.ndarray
    maximum_gap: float


def integrator(law, step: float, clock: float):
    """Build a forward-only integrator with explicit intermediate state records."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Invalid physical step")
    core = law.core
    x = ca.SX.sym("state", core.size1_in(0))
    u = ca.SX.sym("left", core.size1_in(1))
    v = ca.SX.sym("right", core.size1_in(1))
    h = step * clock
    mid = (u + v) / 2

    def field(state, inputs):
        return core(state, inputs, law.point, np.zeros(len(law.ports)))

    k1, y, _ = field(x, u)
    obs = extract(x, k1, y, clock)
    x2 = x + h * k1 / 2
    k2 = field(x2, mid)[0]
    x3 = x + h * k2 / 2
    k3 = field(x3, mid)[0]
    x4 = x + h * k3
    k4 = field(x4, v)[0]
    end = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    stages = ca.vertcat(x[:-1], x2[:-1], x3[:-1], x4[:-1])
    return obs, ca.Function("step", [x, u, v], [end, stages, field(end, v)[1], y])


def trace(stepper, obs: Readout, schedule, time, predicted, parts: int) -> Trace:
    """Check the readout and the entire replay against the published prediction."""
    t, y = np.asarray(time, float), np.asarray(predicted, float)
    if (
        not isinstance(parts, int)
        or not 1 <= parts <= 128
        or len(t) < 2
        or y.shape != t.shape
        or not np.isfinite([t, y]).all()
        or not np.all(np.diff(t) > 0)
        or not np.allclose(np.diff(t), t[1] - t[0], atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected matched observations on a regular grid")
    frac = np.arange(parts, dtype=float)[None, :, None] / parts
    u = np.asarray(schedule.signals)
    if len(u) != len(t):
        raise ValueError("Signal length differs")
    sub = u[:-1, None] + frac * np.diff(u, axis=0)[:, None]
    signal = np.vstack((sub.reshape(-1, u.shape[1]), u[-1:]))
    count = len(signal) - 1
    result = stepper.mapaccum(count)(schedule.start, signal[:-1].T, signal[1:].T)
    states = np.vstack([schedule.start, result[0].full().T[parts - 1 :: parts]])
    stages = result[1].full().T.reshape(count, 4, -1)
    full = np.r_[float(result[3][0]), result[2].full().ravel()]
    if not all(np.isfinite(x).all() for x in (states, full, stages)):
        raise ValueError("Nonfinite state trajectory")
    gap = float(np.max(abs(y - full[::parts])))
    rho, weights = rk4_weights(obs.decay, (t[1] - t[0]) / parts)
    residual = full[1:] - (rho * full[:-1] + obs.drive(stages) @ weights)
    if gap > 1e-8 or np.max(abs(residual)) > 1e-10:
        raise ValueError("Independent reconstruction differs from sealed equations")
    return Trace(states, stages, gap)


def compare(
    obs: Readout,
    trace: Trace,
    measured: np.ndarray,
    period_steps: int,
    dt: float,
    parts: int,
) -> dict:
    """Use the final two full periods, aligned to every solver substep and stage."""
    width = period_steps * parts
    if (
        dt <= 0
        or parts <= 0
        or period_steps < 1
        or len(measured) < 1 + 2 * period_steps
        or len(trace.stages) != (len(measured) - 1) * parts
    ):
        raise ValueError("Need two complete repeated windows")
    last = trace.stages[-width:]
    previous = trace.stages[-2 * width : -width]
    distance = float(np.max(np.linalg.norm(last - previous, axis=-1)))
    ends = measured[::-period_steps][:3][::-1]
    bound = cycle_bound(ends, dt * period_steps, distance, obs.lipschitz)
    return {
        **bound,
        "stage_pairs": width * 4,
        "source_difference": float(np.max(abs(obs.drive(last) - obs.drive(previous)))),
        "per_state_gap": np.max(abs(last - previous), axis=(0, 1)).tolist(),
    }
