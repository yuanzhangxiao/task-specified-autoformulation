"""Numerical challenge using nonlinear copies with positive perturbations.

This module never differentiates an expression. It only interpolates a fixed
schedule and runs the equations with or without a small displacement.
"""

from __future__ import annotations

import casadi as ca
import numpy as np

from scripts.graph_release.flow_solve import _step

from .system import System

OUTPUTS = ("direct", "via", "clamped", "free", "frozen", "contrast")
POWERS = (10, 13, 16, 19, 22, 25, 28)
STABLE = 2e-5
AGREEMENT = 1e-4


def copies(s: System, steps: int):
    """One RK solve for a reference and independent nonlinear interventions."""
    n, m, nu = s.x.numel(), s.measured, len(s.u)
    ref, ports = s.x, s.signals
    dose = ca.SX.sym("positive_increment")
    v = s.observation if not m else s.rhs[:m]
    law = ca.Function("law", [ref, ports], [s.rhs, v])
    dynamic = [ref]
    rates = [s.rhs]
    starts = [s.start]
    signals = [[], [], [], [], []]
    for i in range(m + nu):
        u = ca.SX(ports)
        if i >= m:
            u[i - m] += dose
        hidden = ca.SX.sym(f"memory{i}", s.z)
        if m:
            y = ca.SX(ref[:m])
            if i < m:
                y[i] += dose
            q = ca.vertcat(y, hidden)
            shift = ca.vertcat(y, ref[m:])
            restore = ca.vertcat(ref[:m], hidden)
        else:
            q, shift, restore = hidden, ref, hidden
        move, all_parts = law(q, u)
        dynamic.append(hidden)
        rates.append(move[m:])
        starts.append(s.start[m:])
        signals[0].append(law(shift, u)[1])
        signals[1].append(law(restore, ports)[1])
        signals[2].append(all_parts)
        if i < m:
            continue
        if m:
            full = ca.SX.sym(f"free{i}", n)
            fixed = ca.SX.sym(f"blocked{i}", m)
            dynamic.extend((full, fixed))
            rates.extend((law(full, u)[0], law(ca.vertcat(fixed, ref[m:]), u)[1]))
            starts.extend((s.start, s.start[:m]))
            signals[3].append(full[:m])
            signals[4].append(fixed)
        else:
            signals[3].append(all_parts)
            signals[4].append(signals[0][-1])
    state = ca.vertcat(*dynamic)
    fn = ca.Function("rates", [state, ports, dose], [ca.vertcat(*rates)])
    level = ref[:m] if m else v
    bases = (v, v, v, level, level)
    changes = [
        ca.vec(ca.horzcat(*[q - base for q in per])) / dose
        for per, base in zip(signals, bases, strict=True)
    ]
    read = ca.Function("response", [state, ports, dose], changes)
    intervals = len(s.delta)
    init = np.zeros((state.numel(), intervals))
    init[:, s.reset] = np.vstack(starts)
    reset = np.zeros((1, intervals))
    reset[:, s.reset] = 1
    simulation = _step(fn, steps, False, False).mapaccum(intervals)

    def run(h):
        if not np.isfinite(h) or h <= 0:
            raise ValueError("Expected positive displacement")
        raw, _ = simulation(
            np.zeros(state.numel()), init, reset, s.delta[None, :], s.left, s.right, h
        )
        out = read(raw, s.right, h)
        response = {
            k: np.asarray(r).reshape(-1, len(s.y), intervals).transpose(1, 0, 2)
            for k, r in zip(OUTPUTS[:-1], out, strict=True)
        }
        response["contrast"] = response["free"] - response["frozen"]
        return response

    return run


def relative(a: dict, b: dict):
    """Sup error per signal and target. Unit floor avoids division by tiny effects."""
    return {
        k: float(
            np.max(
                np.max(np.abs(a[k] - b[k]), axis=2)
                / np.maximum(1.0, np.max(np.abs(b[k]), axis=2))
            )
        )
        for k in OUTPUTS
    }


def converge(run):
    """Set the step using only consecutive one-sided Richardson estimates."""
    last = previous = None
    history = []
    for power in POWERS:
        h = 2.0 ** (-power)
        current = run(h)
        if not all(np.isfinite(x).all() for x in current.values()):
            last = previous = None
            history.append({"h": h, "unavailable": True})
            continue
        if last is not None:
            ratio = last[0] / h
            estimate = {
                k: (ratio * current[k] - last[1][k]) / (ratio - 1) for k in OUTPUTS
            }
            if previous is not None:
                delta = max(relative(estimate, previous).values())
                history.append({"h": h, "repeat": delta})
                if np.isfinite(delta) and delta <= STABLE:
                    return estimate, history
            previous = estimate
        last = (h, current)
    return None, history


def check(s: System, steps: int, reference):
    """The variational estimate is visible to the comparison only after convergence."""
    answer, trace = converge(copies(s, steps))
    if answer is None:
        return {"outcome": "unresolved", "history": trace}
    expected = {k: getattr(reference, k)[:, :, : len(s.delta)] for k in OUTPUTS}
    errors = relative(answer, expected)
    result = "agree" if max(errors.values()) <= AGREEMENT else "disagree"
    return {"outcome": result, "history": trace, "errors": errors}
