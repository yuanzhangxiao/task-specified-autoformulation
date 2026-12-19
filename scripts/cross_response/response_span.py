"""Best relative response RMSE from arbitrary linear weights with frozen dynamics."""

from __future__ import annotations

import ast
import math
from fractions import Fraction
from graphlib import TopologicalSorter

import numpy as np
from scipy.linalg import expm

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as tf
from autoformalism.research.input_contrast_revision import POLICY

from . import audit, matrix, measure, pathways, structure

MAX_COLUMNS = 12


def minimum(y: np.ndarray, basis: np.ndarray) -> Fraction:
    """Exact squared residual fraction of the stored binary64 design and data."""
    y, basis = np.asarray(y, float), np.asarray(basis, float)
    if (
        y.ndim != 1
        or basis.ndim != 2
        or basis.shape[0] != len(y)
        or not np.any(y)
        or basis.shape[1] > MAX_COLUMNS
        or not np.isfinite(y).all()
        or not np.isfinite(basis).all()
    ):
        raise ValueError("Expected a finite response and aligned columns")
    # Denominators are powers of two. The common scale cancels in this ratio.
    numbers = [
        [float(x).as_integer_ratio() for x in column]
        for column in np.column_stack((-y, basis)).T
    ]
    scale = max(b for col in numbers for _, b in col)
    cols = [[a * (scale // b) for a, b in col] for col in numbers]
    gram = [
        [
            Fraction(sum(a * b for a, b in zip(left, right, strict=True)))
            for left in cols
        ]
        for right in cols
    ]
    energy = gram[0][0]
    for k in range(len(gram) - 1, 0, -1):
        pivot = gram[k][k]
        if not pivot and not any(gram[k][:k]):
            continue
        if pivot <= 0:
            raise ArithmeticError("Indefinite Gram matrix")
        for i in range(k):
            m = gram[i][k] / pivot
            for j in range(k):
                gram[i][j] -= m * gram[k][j]
    return gram[0][0] / energy


def _reachable(graph: dict, changed: set[str]) -> set[str]:
    seen = set(changed)
    edges = graph["sources"]
    while new := {k for k, s in edges.items() if seen.intersection(s)} - seen:
        seen.update(new)
    return seen


def _difference(expr, env, unit, active, variables):
    """Reduce only additive common forcing. Shared time-varying gains are unsafe."""

    def signals(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} & variables

    def delta(node):
        if not (signals(node) & active):
            return np.zeros_like(unit)
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -delta(node.operand)
            if isinstance(node.op, ast.UAdd):
                return delta(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = node.left, node.right
            if isinstance(node.op, ast.Add):
                return delta(left) + delta(right)
            if isinstance(node.op, ast.Sub):
                return delta(left) - delta(right)
            if isinstance(node.op, ast.Mult):
                if not signals(left):
                    return matrix._coeff(left, env, unit)[-1] * delta(right)
                if not signals(right):
                    return delta(left) * matrix._coeff(right, env, unit)[-1]
            if isinstance(node.op, ast.Div) and not signals(right):
                a = matrix._coeff(right, env, unit)[-1]
                if abs(a) > 1e-6:
                    return delta(left) / a
        raise ValueError("Outside the affine difference grammar")

    return delta(expr)


def drivers(graph: dict, target: str, changed: set[str]) -> tuple[list[str], list[str]]:
    """Expand algebraic signals. Keep every structurally reachable driver."""
    edges = graph["sources"]
    states = set(graph["initializers"])
    if target not in states:
        raise ValueError("Require differential output")
    order = TopologicalSorter(
        {k: set(edges[k]) & (edges.keys() - states) for k in edges.keys() - states}
    )
    leaves = {}
    for k in [*order.static_order(), target]:
        leaves[k] = set().union(*(leaves.get(n, {n}) for n in edges[k]))
    relevant = leaves[target] - {target}
    if target in pathways.upstream(graph, sorted(relevant)):
        raise ValueError("Feedback into a driver")
    seen = _reachable(graph, changed)
    return sorted(relevant & seen), sorted(relevant - seen)


def _operator(model: dict, changed: set[str] | None = None):
    """Rows of the affine difference system after algebraic substitution."""
    s = model["spec"]
    g, f = s["graph"], s["formula"]
    params = model["fit"]["parameters"]
    states = sorted(g["initializers"])
    signals = sorted(set().union(*g["sources"].values()) - g["sources"].keys())
    names = states + signals
    variables = set(signals) | set(g["sources"])
    active = variables if changed is None else _reachable(g, changed)
    if variables.intersection(params):
        raise ValueError("Ambiguous names")
    units = np.eye(len(names) + 1)
    env = {p: v * units[-1] for p, v in params.items()} | dict(
        zip(names, units[:-1], strict=True)
    )
    parser = RestrictedParser()

    def uv(n):
        tree = parser.parse(f["equations"][n], location=n).tree
        return _difference(tree.body, env, units[-1], active, variables)

    alg = g["sources"].keys() - set(states)
    for k in TopologicalSorter(
        {j: set(g["sources"][j]) & alg for j in sorted(alg)}
    ).static_order():
        env[k] = uv(k)
    return states, signals, np.stack([uv(k)[:-1] for k in states])


def _signals(row):
    return (
        {"t": row.time}
        | row.inputs
        | row.auxiliaries
        | {n: [v] * len(row.time) for n, v in row.covariates.items()}
    )


def _system(model: dict, rows: list[dict], pair: dict):
    structure.verify(model)
    train = {r.trajectory_id: r for r in tf._rows(rows, "train")}
    a, b = (train[pair[k]] for k in ("on", "off"))
    g = model["spec"]["graph"]
    if any(
        r["mode"] not in ("observed_initial", "map", "value")
        or r.get("scope", "shared_training") != "shared_training"
        for r in g["initializers"].values()
    ):
        raise ValueError("Require shared initial rules")
    if a.time != b.time or any(a.targets[k][0] != b.targets[k][0] for k in a.targets):
        raise ValueError("Unequal time grid or initial conditions")
    left, right = _signals(a), _signals(b)
    if any(left[k][0] != right[k][0] for k in left):
        raise ValueError("Unequal supplied initial values")
    active = {k for k in left if not np.array_equal(left[k], right[k])}
    j = pair["target"]
    names, inactive = drivers(g, j, active)
    if len(names) > MAX_COLUMNS:
        raise ValueError("Too many columns for the exact projection")
    states, signals, op = _operator(model, active)
    n, d, k = len(states), len(signals), len(names)
    all_names = states + signals
    ind = states.index(j)
    columns = [all_names.index(q) for q in names]
    times = np.array(a.time)
    forcing = (
        np.array([np.subtract(left[t], right[t]) for t in signals])
        .reshape(d, len(times))
        .T
    )
    # Ordering: differential states, supplied signals, slopes, unit responses.
    block = np.zeros((n + 2 * d + k,) * 2)
    block[:n, : n + d] = op
    block[n : n + d, n + d : n + 2 * d] = np.eye(d)
    z0 = n + 2 * d
    for i, idx in enumerate(columns, z0):
        block[i, idx] = 1.0
        block[i, i] = op[ind, ind]
    return (
        names,
        inactive,
        times,
        forcing,
        block,
        n,
        op[ind, columns],
        float(op[ind, ind]),
    )


def _flow(a: np.ndarray, dt: float, steps: int):
    """Step affine forcing including its slope with RK4 or a matrix exponential."""
    if not steps:
        return expm(a * dt)
    eye = np.eye(len(a))
    x = a * (dt / steps)
    power = eye.copy()
    step = eye.copy()
    for i in range(1, 5):
        power = power @ x / i
        step += power
    return np.linalg.matrix_power(step, steps)


def simulate(times, forcing, op, n, steps):
    d = forcing.shape[1]
    z0 = n + 2 * d
    state = np.zeros(len(op))
    cache = {}
    result = [state[z0:]]
    for u, v, dt in zip(forcing[:-1], forcing[1:], np.diff(times), strict=True):
        if dt not in cache:
            cache[dt] = _flow(op, dt, steps)
        state[n : n + d] = u
        state[n + d : z0] = (v - u) / dt
        state = cache[dt] @ state
        result.append(state[z0:])
    return np.asarray(result)


def evaluate(model: dict, rows: list[dict], witness: dict) -> dict:
    """Assess the fixed-upstream scalar equation only. A pass is inconclusive."""
    ref, curves = audit.baseline(model, rows)
    pair = measure.lookup(ref, witness)
    if not pair["informative"] or pair["start"] != witness["start"]:
        raise ValueError("Unavailable response or different scoring interval")
    names, omitted, t, u, op, n, slopes, alpha = _system(model, rows, pair)
    _, target, actual = measure.changes(pair, curves)
    lev = Fraction(POLICY["max_relative_rmse"])
    results = {}
    for substeps in (0, *tf.replay_grid(model["fit"]["rk4_substeps"])):
        X = simulate(t, u, op, n, substeps)[pair["start"] :]
        sq = minimum(target, X)
        gap = float(np.max(abs(X @ slopes - actual)))
        row = {
            "minimum": math.sqrt(float(sq)),
            "excludes": sq > lev * lev,
            "error": gap,
            "columns": X.tolist(),
            "square": [str(sq.numerator), str(sq.denominator)],
        }
        results[str(substeps)] = row
    fine = results[str(2 * model["fit"]["rk4_substeps"])]
    if not np.isclose(
        fine["error"],
        0.0,
        atol=1e-7 * max(abs(pair["observed"]), abs(pair["predicted"])),
    ):
        raise ArithmeticError("Failed to reproduce the fitted response")
    answers = {row["excludes"] for row in results.values()}
    status = "unresolved"
    if answers == {True}:
        status = "excluded_on_stored_columns"
    elif answers == {False}:
        status = "not_excluded"
    if fine["minimum"] > pair["relative_rmse"] + measure.TOL:
        raise ArithmeticError("Incumbent outperformed its computed bound")
    return {
        "status": status,
        "eligible_response": pair["resolved"],
        "limit": float(lev),
        "model": model["artifact_sha256"],
        "target": pair["target"],
        "feedback": alpha,
        "drivers": names,
        "identical": omitted,
        "weights": slopes.tolist(),
        "observed": target.tolist(),
        "measured_error": pair["relative_rmse"],
        "grids": results,
    }
