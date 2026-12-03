"""Fit explicit state equations with causal public inputs and a restricted grammar."""

from __future__ import annotations

import ast
import operator

import casadi as ca
import numpy as np
from scipy.optimize import least_squares

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _call

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def _expression(text: str, environment: dict):
    parsed = RestrictedParser().parse(text, location="proposer expression")
    missing = parsed.symbols - environment.keys()
    if missing:
        raise ValueError(f"Unavailable names {sorted(missing)} in {text}")

    def visit(node):
        if isinstance(node, ast.Name):
            return environment[node.id]
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            return BINARY[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Call):
            return _call(ca, node.func.id, [visit(arg) for arg in node.args])
        raise ValueError("Unsupported expression")

    return visit(parsed.tree.body)


def _bindings(names, vector):
    return {name: vector[i] for i, name in enumerate(names)}


class ExplicitForecast:
    """Construct one RK4 flow from an audited transcription of a model reply."""

    def __init__(self, model: dict, inputs: list[str], substeps: int = 4):
        self.inputs = inputs
        self.states = list(model["states"])
        self.names = sorted(model["parameters"])
        self.params = model["parameters"]
        algebraic = model.get("algebraic", {})
        channels = [*inputs, "T0", *(name + "0" for name in inputs)]
        symbols = [*channels, *self.states, *self.names, *algebraic]
        if len(symbols) != len(set(symbols)) or not all(
            n.isidentifier() for n in symbols
        ):
            raise ValueError("Ambiguous symbols")
        if not self.states or substeps < 1:
            raise ValueError("Need states and positive substeps")
        x = ca.SX.sym("x", len(self.states))
        u = ca.SX.sym("u", len(channels))
        p = ca.SX.sym("p", len(self.names))
        p_env = _bindings(self.names, p)
        env = p_env | _bindings(channels, u) | _bindings(self.states, x)
        pending = dict(algebraic)
        parser = RestrictedParser()
        while pending:
            prev = len(pending)
            for name, value in list(pending.items()):
                if parser.parse(value, location=name).symbols <= env.keys():
                    env[name] = _expression(value, env)
                    del pending[name]
            if len(pending) == prev:
                raise ValueError(
                    f"Cyclic or undeclared algebraic dependencies: {list(pending)}"
                )
        state_eqs = model["states"]
        rhs = ca.Function(
            "rhs",
            [x, u, p],
            [
                ca.vertcat(
                    *[_expression(state_eqs[name]["rhs"], env) for name in self.states]
                )
            ],
        )
        y = _expression(model["target"], env)
        valid = ca.SX(1)
        domains = [
            (x[i], state_eqs[n].get("domain")) for i, n in enumerate(self.states)
        ]
        domains.append((y, model.get("target_domain")))
        for value, domain in domains:
            if domain == "positive":
                valid = ca.logic_and(valid, value > 0)
            elif domain == "nonnegative":
                valid = ca.logic_and(valid, value >= 0)
            elif domain is not None:
                raise ValueError(f"Unsupported state domain {domain}")
        self.observe = ca.Function(
            "observation", [x, u, p], [ca.if_else(valid, y, float("nan"))]
        )
        t0 = ca.SX.sym("T0")
        initial_env = p_env | _bindings(channels, u) | {"T0": t0}
        self.initialize = ca.Function(
            "initial",
            [u, t0, p],
            [
                ca.vertcat(
                    *[
                        _expression(state_eqs[name]["initial"], initial_env)
                        for name in self.states
                    ]
                )
            ],
        )
        dt = ca.SX.sym("dt")
        right = ca.SX.sym("right", len(channels))
        h = dt / substeps
        current = x
        for step in range(substeps):
            left_in = u + (right - u) * (step / substeps)
            mid_in = u + (right - u) * ((step + 0.5) / substeps)
            end_in = u + (right - u) * ((step + 1) / substeps)
            k1 = rhs(current, left_in, p)
            k2 = rhs(current + h * k1 / 2, mid_in, p)
            k3 = rhs(current + h * k2 / 2, mid_in, p)
            k4 = rhs(current + h * k3, end_in, p)
            current = current + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        self.step = ca.Function("step", [x, dt, u, right, p], [current])

    def panel(self, rows: dict):
        """Compile an event-major vector of predictions without future observations."""
        p = ca.MX.sym("p", len(self.names))
        curves = []
        lengths = []
        for event in rows.values():
            t = np.asarray(event["time"], dtype=float)
            values = [event["supplied"][name] for name in self.inputs]
            x = np.stack(values) if values else np.empty((0, len(t)))
            if len(t) < 2 or not np.all(np.diff(t) > 0) or not np.isfinite(x).all():
                raise ValueError("Invalid time or supplied values")
            # The target initial and initial supplied readings are fixed covariates.
            # A literal time-zero RHS can refer to them without using future targets.
            readings = np.r_[event["initial"], x[:, 0]]
            fixed = np.repeat(readings[:, None], len(t), axis=1)
            u = ca.DM(np.vstack((x, fixed)))
            initial = self.initialize(u[:, 0], event["initial"], p)
            params = ca.repmat(p, 1, len(t))
            trajectory = self.step.mapaccum(len(t) - 1)(
                initial, ca.DM(np.diff(t)).T, u[:, :-1], u[:, 1:], params[:, :-1]
            )
            state = ca.horzcat(initial, trajectory)
            y = self.observe.map(len(t))(state, u, params)
            curves.append(y.T)
            lengths.append(len(t))
        all_y = ca.vertcat(*curves)
        fun = ca.Function("pred", [p], [all_y])
        # There are many more samples than parameters; directional forward sweeps
        # avoid constructing an adjoint sweep per time point.
        jac = ca.jtimes(all_y, p, ca.MX.eye(len(self.names)))
        deriv = ca.Function("gradient", [p], [jac])
        return fun, deriv, lengths


def fit(
    model: ExplicitForecast,
    inputs: dict,
    observations: dict,
    warm=None,
    max_nfev: int = 45,
) -> dict:
    """Fit one common coefficient vector to full training rollouts."""
    pred, jac, _ = model.panel(inputs)
    target = np.concatenate([observations[k] for k in inputs])
    scale = max(float(np.std(target)), 1e-6)
    lower, upper, start = (
        (
            np.array(x)
            for x in zip(
                *[
                    (*model.params[name]["bounds"], model.params[name]["start"])
                    for name in model.names
                ],
                strict=True,
            )
        )
        if model.names
        else (np.array([]),) * 3
    )
    if (
        not np.isfinite(np.r_[lower, upper, start]).all()
        or np.any(lower >= upper)
        or np.any((start < lower) | (start > upper))
    ):
        raise ValueError("Invalid numerical parameter limits")

    def residual(p):
        y = np.asarray(pred(p)).ravel()
        if np.isfinite(y).all() and np.max(np.abs(y)) < 1e12:
            return (y - target) / scale
        return np.full_like(target, 1e12)

    def grad(p):
        g = np.asarray(jac(p)) / scale
        return (
            g
            if np.isfinite(g).all() and np.max(np.abs(g), initial=0) < 1e30
            else np.zeros_like(g)
        )

    if not model.names:
        cost = float(np.mean(residual(start) ** 2))
        return (
            {"parameters": [], "loss": cost, "starts": []}
            if cost < 1e20
            else {"failure": "Nonfinite or out-of-domain forecast"}
        )
    starts = [start]
    if warm is not None:
        starts.insert(0, np.array(warm))
    # Uniform changes in parameter scale and label-independent perturbation.
    rng = np.random.default_rng(1281)
    for factor in [0.5, 1.5]:
        delta = factor * np.exp(rng.normal(0, 0.25, len(start)))
        starts.append(np.clip(start * delta, lower, upper))
    best = None
    diagnostics = []
    for initial in starts:
        if np.max(np.abs(residual(initial))) >= 1e12:
            diagnostics.append({"reason": "nonfinite or out-of-domain start"})
            continue
        try:
            result = least_squares(
                residual,
                initial,
                jac=grad,
                bounds=(lower, upper),
                x_scale=np.maximum(np.abs(initial), 0.1),
                max_nfev=max_nfev,
            )
            loss = float(np.mean(residual(result.x) ** 2))
            diagnostics.append({"loss": loss, "nfev": result.nfev})
            if (
                np.isfinite(loss)
                and loss < 1e20
                and (best is None or loss < best["loss"])
            ):
                best = {"parameters": result.x.tolist(), "loss": loss}
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            diagnostics.append({"reason": str(exc)})
    return (best or {"failure": "No finite fitted rollout"}) | {"starts": diagnostics}
