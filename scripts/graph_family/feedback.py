"""Allow the measured scalar to affect one bounded upstream coordinate."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from scripts.graph_diagnosis import order
from scripts.graph_findings import replay
from scripts.orion_feedback import data

from . import edits, flow, optimize, partition, predict, search

TOL = 1e-3
HIDDEN = ("m", "x", "v")


def candidates() -> tuple[str, ...]:
    """Inspect the graph including every term, even mutually exclusive ones."""
    whole = {k: set(v) for k, v in partition.BASE.items()}
    for term in edits.MENU:
        for driver, name in partition.added(term):
            whole[name].add(driver)
    if order.feedback_path(whole, "y"):
        return ()
    return tuple(
        k for k in HIDDEN if order.feedback_path(whole | {k: whole[k] | {"y"}}, "y")
    )


def field(z, u, p, terms, receive: str, lib=math, cut=False):
    """Keep the same inward derivatives on the faces of the hidden box."""
    dx = list(edits.field(z, u, p[:-1], terms, lib, cut))
    j = HIDDEN.index(receive)
    scale = p[9] if j == 0 else 1.0
    dx[j] += p[-1] * (1 - (scale * z[j]) ** 2) * lib.tanh(z[-1]) / scale
    return dx


@lru_cache(maxsize=12)
def _flow(terms: tuple[str, ...], receive: str, steps: int, jac: bool, cut: bool):
    """Advance all events on the parent mesh and differentiate through restarts."""
    import casadi as ca

    edits.validate(terms)
    n = edits.N + len(terms) + 1
    z = ca.SX.sym("z", 4)
    p = ca.SX.sym("p", n)
    knot = ca.SX.sym("knot", 5)
    dt, left, right, restart, y0 = ca.vertsplit(knot)
    a = ca.if_else(restart, ca.vertcat(0, p[10], p[11], y0), z)

    def f(vec, drive):
        return ca.vertcat(
            *field(ca.vertsplit(vec), drive, ca.vertsplit(p), terms, receive, ca, cut)
        )

    middle = (left + right) / 2
    k1 = f(a, left)
    k2 = f(a + dt * k1 / 2, middle)
    k3 = f(a + dt * k2 / 2, middle)
    k4 = f(a + dt * k3, right)
    out = a + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    initial, advance, signal = z, out, out
    if jac:
        deriv = ca.SX.sym("sens", 4, n)
        full = ca.jacobian(out, p) + ca.jacobian(out, z) @ deriv
        initial = ca.vertcat(z, ca.vec(deriv))
        advance = ca.vertcat(out, ca.vec(full))
        signal = ca.horzcat(out[-1], full[-1, :]).T
    step = ca.Function("step", [initial, p, knot], [advance, signal])
    theta = ca.MX.sym("theta", n)
    schedule = ca.MX.sym("drive", 5, steps)
    _, series = step.mapaccum(steps)(ca.DM.zeros(initial.numel()), theta, schedule)
    return ca.Function("simulate", [theta, schedule], [ca.densify(series)])


def simulate(grid, terms, receive, p, *, jac=False, cut=False):
    """The right hand side sees only the supplied command and simulated state."""
    if receive is None:
        return flow.Flow(grid, terms, jac=jac, cut=cut).evaluate(p)
    fn = _flow(terms, receive, len(grid.steps), jac, cut)
    vals = np.asarray(fn(p, grid.steps.T)).T[grid.take]
    if not np.isfinite(vals).all() or abs(vals).max() > 1e25:
        raise ValueError("Unresolved integration")
    return vals


def solve(
    panel: optimize.Panel,
    terms: tuple[str, ...],
    p: np.ndarray,
    receive: str,
    locked: bool,
    cap: int = optimize.CAP,
) -> dict:
    """One zero-gain start with the original objective, bounds and call cap."""
    low, high = edits.bounds(terms)
    if (
        receive not in candidates()
        or cap < 1
        or p.shape != low.shape
        or not np.all((low <= p) & (p <= high))
    ):
        raise ValueError("Invalid start or hidden feedback edge")
    start = np.r_[p, 0.0]
    live = optimize.live(start, locked)
    opt, loss, calls, bad = None, np.inf, 0, 0
    jac = np.zeros((len(panel.y), len(live)))

    def objective(q):
        nonlocal opt, loss, calls, bad
        calls += 1
        x = start.copy()
        x[live] = q
        try:
            pred = simulate(panel.grid, terms, receive, x, jac=True)
        except (ArithmeticError, ValueError):
            bad += 1
            jac.fill(0)
            return np.full_like(panel.y, 1e10)
        err = panel.grid.w * (pred[:, 0] - panel.y)
        jac[:] = panel.grid.w[:, None] * pred[:, 1 + live]
        score = float(err @ err)
        if score < loss:
            opt, loss = x, score
        return err

    try:
        info = least_squares(
            objective,
            start[live],
            jac=lambda _: jac.copy(),
            bounds=(np.r_[low, -edits.CAP][live], np.r_[high, edits.CAP][live]),
            max_nfev=cap,
            ftol=1e-9,
            x_scale="jac",
        )
        status = str(info.message)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        status = type(exc).__name__
    if calls > cap:
        raise ValueError("Exceeded fitting budget")
    return {
        "calls": calls,
        "bad": bad,
        "cap": cap,
        "solver": status,
        "terms": list(terms),
        "start": start.tolist(),
        "point": None if opt is None else opt.tolist(),
        "loss": None if opt is None else loss,
    }


def check(
    panel: optimize.Panel, terms: tuple[str, ...], receive: str, p: np.ndarray
) -> dict:
    """Use the original activity, state bound, stress and integration checks."""
    from functools import partial

    run = partial(simulate, terms=terms, receive=receive)
    low = run(panel.fine, p=p)[:, -1]
    high = run(panel.finer, p=p)
    w = panel.fine.w

    def move(grid, params, **opts):
        return float(np.linalg.norm(w * (run(grid, p=params, **opts)[:, -1] - low)))

    probes = {
        "input": move(panel.idle, p),
        "memory_to_loop": move(panel.fine, p, cut=True),
    }
    for name, i, scale in (
        ("storage_rate", 0, 0.0),
        ("positive_feedback", 4, 0.95),
        ("opposition", 5, 0.95),
        ("production", 13, 0.95),
    ):
        q = p.copy()
        q[i] *= scale
        probes[name] = move(panel.fine, q)
    gap = float(abs(high[:, -1] - low).max())
    excess = float(np.max(abs(high[:, :3]) - np.array([1 / p[9], 1.0, 1.0])))
    stress = run(panel.stress, p=p)[:, -1]
    n = len(low)
    sensitivity = 0.5 * sum(
        float(np.sum((w * (stress[i : i + n] - low)) ** 2)) for i in (0, n)
    )
    plate = stress[2 * n :]
    extra = float(
        np.mean((plate - np.clip(plate, panel.y.min() - 0.5, panel.y.max() + 0.5)) ** 2)
    )
    loss = float(np.sum((w * (high[:, -1] - panel.y)) ** 2))
    result = {
        "grid_difference": gap,
        "training_nmse": loss,
        "boundary_excess": excess,
        "activity": probes,
        "stress_sensitivity": sensitivity,
        "stress_excess": extra,
        "stress_loss": loss + sensitivity + extra,
    }
    if gap > TOL or excess > 1e-6 or min(probes.values()) <= 1e-5:
        result["failure"] = "integration, latent domain or pathway check"
    return result


def export(parent: dict, trial: dict, receive: str | None) -> dict:
    """Keep the original export machine readable and the new edge separate."""
    point = trial["point"]
    added = None
    if receive is not None:
        if receive not in candidates():
            raise ValueError("Invalid feedback destination")
        point, gain = point[:-1], point[-1]
        added = {"state": receive, "gain": gain}
    return {"baseline": search.export(parent, point, trial["terms"]), "feedback": added}


def forecast(model: dict, request: dict) -> dict:
    """Predict from a measured start. Validate every later point independently."""
    from . import prefix

    if set(model) != {"baseline", "feedback"}:
        raise ValueError("Unknown extension")
    graph, edge = model["baseline"], model["feedback"]
    if edge is None:
        return prefix.calculate(graph, request)
    if (
        set(edge) != {"state", "gain"}
        or edge["state"] not in candidates()
        or type(edge["gain"]) not in (float, int)
        or not abs(edge["gain"]) <= edits.CAP
    ):
        raise ValueError("Unknown feedback or gain")
    terms, point = predict.unpack(graph)
    p = np.r_[point, edge["gain"]]
    raw = data.event(request, graph["input"], graph["target"], training=False)
    s = graph["scales"]
    a, b = graph["orientation"]
    z = data.normalize(s, raw)
    e = data.Event(z.t, a * z.u, b * z.y)
    arg = p.tolist()
    try:
        values = replay.piecewise(
            e.t,
            e.u,
            [0.0, p[10], p[11], e.y[0]],
            lambda v, u: field(v.tolist(), float(u[0]), arg, terms, edge["state"]),
        )
        if np.any(abs(values[:, :3]) > np.array([1 / p[9], 1.0, 1.0]) + 1e-6):
            raise ArithmeticError("Latent domain violation")
        y = values[:, -1]
        for factor in (4, 8, 16, 32):
            ref = simulate(flow.Inputs([e], factor), terms, edge["state"], p)[:, -1]
            gap = float(abs(y[1:] - ref).max())
            if gap <= TOL:
                break
    except (ValueError, ArithmeticError) as exc:
        return {"failure": str(exc)}
    output = b * y * s["output"] + s["output_origin"]
    output[0] = raw.y[0]
    return {
        "predicted": output.tolist(),
        "gap": gap,
        "review": gap > TOL,
        "mesh": factor,
    }
