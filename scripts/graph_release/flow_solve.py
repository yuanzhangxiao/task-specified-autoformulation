"""Continuous-time coefficient fitting with explicit sensitivities and replay.

Only a finite set of typed operations can be constructed. All states are
scaled by training statistics and time by the median fitting duration.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import casadi as ca
import numpy as np
from scipy.optimize import least_squares

from autoformalism.research.integrated_forecast import inputs

from . import basis, construct
from .flow_terms import POLICY, Atom, transform


def parameters(equations: list, info: dict) -> tuple[np.ndarray, ...]:
    """An interval-regression coefficient initializes each continuous search."""
    values, low, high, weights = [], [], [], []
    for equation in equations:
        for term in equation["terms"]:
            a = Atom.parse(term["atom"])
            weights.append(len(values))
            values.extend([term["gain"], *term["seed"]])
            span = max(100.0, min(5000.0, 10 * abs(term["gain"])))
            low.append(-span)
            high.append(span)
            if len(term["seed"]) != int(a.depth > 0) + int(a.shape):
                raise ValueError("Misspecified continuous parameters")
            if a.depth:
                low.append(info["min_rate"])
                high.append(info["max_rate"])
            if a.shape:
                low.append(0.02)
                high.append(40.0)
    if not all(isfinite(v) for v in values):
        raise ArithmeticError("Nonfinite parameter")
    return (
        np.asarray(values, float),
        np.asarray(low),
        np.asarray(high),
        np.array(weights, int),
    )


def bind(equations: list, theta: np.ndarray) -> list:
    result = deepcopy(equations)
    j = 0
    for eq in result:
        for term in eq["terms"]:
            term["gain"] = float(theta[j])
            n = len(term["seed"])
            term["seed"] = theta[j + 1 : j + 1 + n].tolist()
            j += n + 1
    if j != len(theta):
        raise ValueError("Unexpected extra parameter")
    return result


def display(model: dict) -> list[str]:
    """Render the normalized differential system, including initial states."""
    text = []
    for eq in model["equations"]:
        y = eq["output"]
        additions = []
        for idx, term in enumerate(eq["terms"]):
            t = Atom.parse(term["atom"])
            names = t.names
            q = f"{term['seed'][-1]:.9g}" if t.shape else ""
            u = names[0] if names else "1"

            def op(x, t=t, q=q, names=names):
                if t.transform == "product":
                    return "*".join(names)
                return {
                    "one": "1",
                    "linear": x,
                    "square": x + "^2",
                    "cube": x + "^3",
                    "saturation": f"{x}/(1+{q}*abs({x}))",
                    "hill": f"{x}^2/(1+({q}*{x})^2)",
                    "hyperbolic": f"tanh({q}*{x})",
                    "sine": f"sin({q}*{x})",
                }[t.transform]

            value = u if t.state == "after" else op(u)
            for j in range(t.depth):
                z = f"af_{y}_{idx}_{j}"
                text.append(f"d({z})/ds = {term['seed'][0]:.9g}*({value} - {z})")
                text.append(f"{z}(0) = 0")
                value = z
            if t.state == "after":
                value = op(value)
            if t.modulated:
                value += "*" + y
            additions.append(f"({term['gain']:.9g})*{value}")
        text.append(f"d({y})/ds = " + (" + ".join(additions) or "0"))
        text.append(f"{y}(0) = measured")
    return text


def _rhs(equations: list, info: dict, npar: int):
    labels = [eq["output"] for eq in equations]
    depth = sum(Atom.parse(t["atom"]).depth for eq in equations for t in eq["terms"])
    x = ca.SX.sym("x", len(labels) + depth)
    u = ca.SX.sym("u", len(info["external"]))
    p = ca.SX.sym("theta", npar)
    env = {k: x[i] for i, k in enumerate(labels)}
    env.update({k: u[i] for i, k in enumerate(info["external"])})
    observed = []
    hidden = []
    cursor = 0
    for eq in equations:
        dx = 0.0
        for term in eq["terms"]:
            atom = Atom.parse(term["atom"])
            gain = p[cursor]
            cursor += 1
            rate = p[cursor] if atom.depth else None
            cursor += int(atom.depth > 0)
            shape = p[cursor] if atom.shape else None
            cursor += int(atom.shape)
            v = env[atom.names[0]] if atom.names else 1.0
            if atom.transform == "product":
                v *= env[atom.names[1]]
            elif atom.state != "after" and atom.names:
                v = transform(atom.transform, v, shape, ca)
            for _ in range(atom.depth):
                h = x[len(labels) + len(hidden)]
                hidden.append(rate * (v - h))
                v = h
            if atom.state == "after":
                v = transform(atom.transform, v, shape, ca)
            if atom.modulated:
                v *= env[eq["output"]]
            dx += gain * v
        observed.append(dx)
    derivative = ca.vertcat(*observed, *hidden)
    if len(labels) + depth != derivative.numel() or cursor != npar:
        raise ValueError("Incomplete RHS")
    return ca.Function("rhs", [x, u, p], [derivative])


def _step(rhs, steps: int, held: bool, gradient: bool):
    """Differentiate the RK step, then propagate its tangents along all events."""
    nx, nu, np_ = map(rhs.size1_in, range(3))
    start = ca.SX.sym("start", nx)
    dt = ca.SX.sym("dt")
    reset = ca.SX.sym("reset")
    left = ca.SX.sym("left", nu)
    right = ca.SX.sym("right", nu)
    p = ca.SX.sym("p", np_)
    x = ca.SX.sym("x", nx)
    sys = x
    trace = []
    h = dt / steps
    gap = ca.SX.zeros(nu, 1) if held else right - left
    for i in range(steps):
        a = left + gap * (i / steps)
        b = left + gap * ((i + 0.5) / steps)
        c = left + gap * ((i + 1) / steps)
        k1 = rhs(sys, a, p)
        k2 = rhs(sys + 0.5 * h * k1, b, p)
        k3 = rhs(sys + 0.5 * h * k2, b, p)
        k4 = rhs(sys + h * k3, c, p)
        sys = sys + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        trace.append(sys)
    par = [start, reset, dt, left, right, p]
    if gradient:
        sens = ca.SX.sym("sens", nx, np_)
        dx = ca.jacobian(sys, x) @ sens + ca.jacobian(sys, p)
        joint = ca.vertcat(x, ca.vec(sens))
        init = ca.vertcat(start, ca.SX.zeros(nx * np_, 1))
        result = ca.vertcat(sys, ca.vec(dx))
        update = ca.substitute(result, joint, ca.if_else(reset, init, joint))
        return ca.Function("advance", [joint, *par], [update])
    dense = ca.substitute(ca.horzcat(*trace), x, ca.if_else(reset, start, x))
    return ca.Function("audit", [x, *par], [dense[:, -1], dense])


@dataclass
class Batch:
    start: np.ndarray
    reset: np.ndarray
    delta: np.ndarray
    left: np.ndarray
    right: np.ndarray
    sizes: np.ndarray
    initials: np.ndarray

    def args(self, states: int):
        first = np.vstack(
            (self.start, np.zeros((states - len(self.start), len(self.delta))))
        )
        return (first, self.reset[None, :], self.delta[None, :], self.left, self.right)


def batch(c: dict, info: dict, events: list[dict]) -> Batch:
    """Pack variable grids. Resets zero hidden states and parameter sensitivities."""
    if not events:
        raise ValueError("Need events")
    data = [basis.grid(e, c, 1) for e in events]
    scales = info["scale"]
    sizes = np.array([len(r.time) - 1 for r in data])
    delta = np.concatenate([np.diff(r.time) / info["duration"] for r in data])
    reset = np.zeros(len(delta))
    idx = np.cumsum(np.r_[0, sizes[:-1]])
    reset[idx] = 1.0
    starts = np.asarray([[r.starts[y] / scales[y] for r in data] for y in c["targets"]])
    first = np.zeros((len(starts), len(delta)))
    first[:, idx] = starts

    def gather(col):
        values = [
            [r.signals[u][col] / scales[u] for r in data] for u in info["external"]
        ]
        if not values:
            return np.empty((0, len(delta)))
        return np.vstack([np.concatenate(v) for v in values])

    return Batch(
        first,
        reset,
        delta,
        gather(slice(None, -1)),
        gather(slice(1, None)),
        sizes,
        starts,
    )


class Engine:
    """Batch forward integration. No future target vector in this class."""

    def __init__(self, model: dict, data: Batch, steps: int, *, gradient: bool):
        c, info = model["contract"], model["settings"]
        self.labels = c["targets"]
        eqs = model["equations"]
        if (
            self.labels != [eq["output"] for eq in eqs]
            or model["rule"] not in POLICY["conventions"]
        ):
            raise ValueError("Unexpected target order or forcing semantics")
        vals, *_ = parameters(eqs, info)
        rhs = _rhs(eqs, info, len(vals))
        self.nx = rhs.size1_in(0)
        self.steps = steps
        self.n = len(data.delta)
        self.kernel = _step(rhs, steps, model["rule"] == "left", gradient).mapaccum(
            self.n
        )
        self.init = np.zeros(self.nx * (1 + len(vals) if gradient else 1))
        self.args = data.args(self.nx)
        self.npar = len(vals)
        self.data = data
        self.gradient = gradient
        self.width = len(self.labels)

    def run(self, params):
        result = self.kernel(
            self.init, *self.args, np.broadcast_to(params[:, None], (self.npar, self.n))
        )
        if self.gradient:
            z = np.asarray(result)
            pred = z[: self.width]
            jac = z[self.nx :].reshape(self.npar, self.nx, self.n)[:, : self.width]
            return pred, jac.transpose(1, 2, 0)
        return np.asarray(result[0])[: self.width], np.asarray(result[1])


def _weights(c, info, records):
    return np.array(
        [info["scale"][y] / t.scale for y, t in zip(c["targets"], records, strict=True)]
    )[:, None]


def optimize(model: dict, data: Batch, records: list, steps: int, calls: int) -> dict:
    """Full-event rollout fitting of gains, pole locations and shape parameters."""
    c = model["contract"]
    values, lower, upper, _ = parameters(model["equations"], model["settings"])
    if not len(values):
        return model | {"evaluations": 0}
    start = np.clip(values, lower + 1.0e-9, upper - 1.0e-9)
    simulator = Engine(model, data, steps, gradient=True)
    weights = _weights(c, model["settings"], records)
    outputs = np.vstack([(t.initial + t.change) / t.scale for t in records])
    signs = np.array([t.domain != "unrestricted" for t in records])
    x0 = None
    metrics = None

    def loss(x):
        nonlocal x0, metrics
        if x0 is not None and np.array_equal(x0, x):
            return metrics
        prediction, gradient = simulator.run(x)
        if (
            not np.isfinite(prediction).all()
            or not np.isfinite(gradient).all()
            or np.max(np.abs(prediction)) > 1.0e6
            or np.max(np.abs(gradient)) > 1.0e20
        ):
            metrics = (np.full(outputs.size, 1.0e10), np.zeros((outputs.size, len(x))))
        else:
            residual = prediction * weights - outputs
            tangent = weights[:, :, None] * gradient
            # An explicit penalty helps optimization. Dense sign gates below
            # remain mandatory even if the optimizer terminates early.
            violation = (prediction < 0) & signs[:, None]
            residual[violation] *= 4
            tangent[violation] *= 4
            metrics = (residual.ravel(), tangent.reshape(-1, len(x)))
        x0 = x.copy()
        return metrics

    fit = least_squares(
        lambda x: loss(x)[0],
        start,
        jac=lambda x: loss(x)[1],
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=calls,
        ftol=1.0e-9,
        xtol=1.0e-9,
        gtol=1.0e-9,
    )
    return model | {
        "equations": bind(model["equations"], fit.x),
        "evaluations": int(fit.nfev),
        "terminated": bool(fit.success),
    }


def valid(c: dict, data: Batch, signals: np.ndarray, trace: np.ndarray) -> None:
    if (
        not np.isfinite(trace).all()
        or not np.isfinite(signals).all()
        or np.max(np.abs(trace)) > 1.0e6
    ):
        raise ArithmeticError("Numerical or magnitude failure")
    for j, y in enumerate(c["targets"]):
        domain = c["domains"].get(y, "unrestricted")
        low = min(data.initials[j].min(), trace[j].min())
        if (domain == "positive" and low <= 0.0) or (
            domain == "nonnegative" and low < -1.0e-10
        ):
            raise ValueError("Leaves declared domain on refined grid")


def verify(model: dict, data: Batch, records: list) -> dict:
    c, info = model["contract"], model["settings"]
    params, _, _, gains = parameters(model["equations"], info)
    coarse, jac = Engine(model, data, POLICY["stride"], gradient=True).run(params)
    pred, trace = Engine(model, data, POLICY["verify"], gradient=False).run(params)
    valid(c, data, pred, trace)
    if not np.isfinite(jac).all() or not np.isfinite(coarse).all():
        raise ArithmeticError("Nonfinite coarse replay")
    weighted = jac * _weights(c, info, records)[:, :, None] * params
    effects = (
        np.linalg.norm(weighted.reshape(-1, len(params)), axis=0) / np.sqrt(pred.size)
        if len(params)
        else []
    )
    strength = [float(effects[k]) for k in gains]
    active = all(np.isfinite(v) and v >= POLICY["min_active"] for v in strength)
    checks = {}
    for j, (y, t) in enumerate(zip(c["targets"], records, strict=True)):
        error = t.initial + t.change - pred[j] * info["scale"][y]
        mean, worst = t.scores(error)
        mismatch = np.sqrt(
            np.mean(((pred[j] - coarse[j]) * info["scale"][y] / t.scale) ** 2)
        )
        allowed = bool(
            error @ error <= t.limit
            and (t.worst is None or worst <= t.worst)
            and (t.bound is None or np.max(np.abs(error)) <= t.bound)
        )
        checks[y] = {
            "mean": mean,
            "worst": worst,
            "adequate": allowed,
            "mesh": float(mismatch),
        }
    ok = all(
        r["adequate"] and r["mesh"] <= construct.POLICY["agreement"]
        for r in checks.values()
    )
    return {
        "targets": checks,
        "active": active,
        "sensitivity": strength,
        "accepted": bool(active and ok),
        "mean": float(np.mean([r["mean"] for r in checks.values()])),
    }


def predict(model: dict, events: list[dict]) -> list[dict]:
    c = model["contract"]
    info = model["settings"]
    data = batch(c, info, events)
    params, *_ = parameters(model["equations"], info)
    # Do not extrapolate the solver beyond its verified maximum temporal gap.
    steps = max(POLICY["verify"], int(np.ceil(info["max_rate"] * data.delta.max() * 2)))
    if steps > 256:
        raise ArithmeticError("Unverified forecast step")
    pred, trace = Engine(model, data, steps, gradient=False).run(params)
    valid(c, data, pred, trace)
    coarse, _ = Engine(model, data, max(1, steps // 2), gradient=False).run(params)
    if not np.isfinite(coarse).all() or np.max(np.abs(coarse - pred)) > 0.002:
        raise ArithmeticError("Forecast mesh disagreement")
    start = 0
    result = []
    for i, n in enumerate(data.sizes):
        result.append(
            {
                y: [
                    float(data.initials[j, i] * info["scale"][y]),
                    *(pred[j, start : start + n] * info["scale"][y]).tolist(),
                ]
                for j, y in enumerate(c["targets"])
            }
        )
        start += n
    return result


def prepare(c, info, rows):
    return batch(c, info, [inputs(r) for r in rows]), [
        construct.outcome(c, rows, y) for y in c["targets"]
    ]
