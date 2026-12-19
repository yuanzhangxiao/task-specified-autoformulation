"""Independent analytic time stepping for the fixed affine subset of the grammar.

All coefficients are already fitted. This is a numerical cross-check. Nonlinear
state terms and denominators requiring numerical guards are explicitly refused.
"""

from __future__ import annotations

import ast
import math
from graphlib import TopologicalSorter

import numpy as np
from scipy.linalg import expm

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as solver

from . import structure


def _coeff(expr: ast.AST, env: dict, unit: np.ndarray) -> np.ndarray:
    """Admit affine dependence on states and varying inputs at fixed parameters."""
    if isinstance(expr, ast.Name):
        return env[expr.id]
    if isinstance(expr, ast.Constant):
        return unit * float(expr.value)
    if isinstance(expr, ast.UnaryOp):
        x = _coeff(expr.operand, env, unit)
        if isinstance(expr.op, ast.USub):
            return -x
        if isinstance(expr.op, ast.UAdd):
            return x
    if isinstance(expr, ast.BinOp):
        a = _coeff(expr.left, env, unit)
        b = _coeff(expr.right, env, unit)
        if isinstance(expr.op, ast.Add):
            return a + b
        if isinstance(expr.op, ast.Sub):
            return a - b
        if isinstance(expr.op, ast.Mult):
            if not np.any(a[:-1]):
                return a[-1] * b
            if not np.any(b[:-1]):
                return b[-1] * a
        if isinstance(expr.op, ast.Div) and not np.any(b[:-1]) and abs(b[-1]) > 1e-6:
            return a / b[-1]
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and len(expr.args) == 1
    ):
        a = _coeff(expr.args[0], env, unit)
        if not np.any(a[:-1]) and expr.func.id in {"exp", "abs"}:
            return unit * {"exp": math.exp, "abs": abs}[expr.func.id](a[-1])
    raise ValueError("Outside the independent affine replay grammar")


def simulate(model: dict, rows: list[dict]):
    """Matrix exponential for an affine system and linearly interpolated signals."""
    structure.verify(model)
    train = solver._rows(rows, "train")
    g, f = model["spec"]["graph"], model["spec"]["formula"]
    parameters = model["fit"]["parameters"]
    names = sorted(model["contract"]["targets"])
    states = sorted(g["initializers"])
    equations = set(g["sources"])
    algebraic = equations - set(states)
    inputs = sorted(set().union(*g["sources"].values()) - equations)
    n, d = len(states), len(inputs)
    parser = RestrictedParser()
    eye = np.eye(n + 2 * d + 1)
    unit = eye[-1]
    fixed = {k: unit * v for k, v in parameters.items()}
    env = fixed | dict(zip(states + inputs, eye[: n + d], strict=True))

    def expression(k):
        return _coeff(parser.parse(f["equations"][k], location=k).tree.body, env, unit)

    for k in TopologicalSorter(
        {a: set(g["sources"][a]) & algebraic for a in sorted(algebraic)}
    ).static_order():
        env[k] = expression(k)
    # Vector (x,u,slope,1). Integrate the states and ramp each supplied value.
    op = np.zeros_like(eye)
    op[:n] = np.array([expression(k) for k in states])
    op[n : n + d, n + d : n + 2 * d] = np.eye(d)
    readout = np.array([env[k] for k in names])
    initial_order = list(
        TopologicalSorter(
            {k: r.get("state_initials", []) for k, r in g["initializers"].items()}
        ).static_order()
    )
    transitions = {}
    curves = []
    for row in train:
        supplied = (
            {"t": row.time}
            | row.inputs
            | row.auxiliaries
            | {k: [v] * len(row.time) for k, v in row.covariates.items()}
        )
        initial = fixed | {
            k: float(v[0]) * unit for k, v in (supplied | row.targets).items()
        }
        for k in initial_order:
            rule = g["initializers"][k]
            if rule["mode"] == "observed_initial":
                value = initial[rule["channel"]]
            else:
                tree = parser.parse(f["initializers"][k], location=k).tree
                value = _coeff(tree.body, initial, unit)
            initial["state0_" + k] = value
        x = np.array([initial["state0_" + k][-1] for k in states])
        u = np.array([supplied[k] for k in inputs], float).reshape(d, len(row.time)).T
        history = []
        for j in range(len(row.time)):
            z = np.concatenate((x, u[j], np.zeros(d), [1.0]))
            history.append(readout @ z)
            if j + 1 == len(row.time):
                break
            dt = row.time[j + 1] - row.time[j]
            if dt not in transitions:
                transitions[dt] = expm(op * dt)[:n]
            z[n + d : n + 2 * d] = (u[j + 1] - u[j]) / dt
            x = transitions[dt] @ z
        if not np.isfinite(history).all():
            raise ArithmeticError("Nonfinite affine replay")
        curves.append(
            {
                "trajectory_id": row.trajectory_id,
                "time": list(row.time),
                "observed": {k: list(v) for k, v in row.targets.items()},
                "predicted": dict(
                    zip(names, np.array(history).T.tolist(), strict=True)
                ),
            }
        )
    return curves


def discrepancy(model: dict, rows: list[dict], baseline: dict):
    """Maximum absolute discrepancy over all target samples in native units."""
    curves = simulate(model, rows)
    return {
        k: max(
            float(
                np.max(
                    abs(
                        np.subtract(
                            c["predicted"][k],
                            baseline[c["trajectory_id"]]["predicted"][k],
                        )
                    )
                )
            )
            for c in curves
        )
        for k in model["contract"]["targets"]
    }
