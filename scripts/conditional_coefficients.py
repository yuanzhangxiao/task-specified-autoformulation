"""Find and profile coefficients entering the entire discrete predictor affinely.

The conditional solution is a numerical diagnostic. It ignores sign, intervention
and other retention constraints, and cannot rule out gains from changing the
remaining coefficients.
"""

from __future__ import annotations

import ast
from graphlib import TopologicalSorter

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as solver


def _conflicts(graph: dict, formula: dict, free: set[str]) -> dict[str, set[str]]:
    """Conservative dependencies at every RK stage, irrespective of initial values."""
    parser = RestrictedParser()
    blocked: dict[str, set[str]] = {k: set() for k in free}

    def forbid(names: set[str]) -> None:
        for p in names:
            blocked[p].add(p)

    def visit(node: ast.expr, env: dict[str, set[str]]) -> set[str]:
        if isinstance(node, ast.Constant):
            return set()
        if isinstance(node, ast.Name):
            return env.get(node.id, set())
        if isinstance(node, ast.UnaryOp):
            return visit(node.operand, env)
        if isinstance(node, ast.Call):
            args = set().union(*(visit(a, env) for a in node.args))
            forbid(args)
            return args
        if not isinstance(node, ast.BinOp):
            raise ValueError("Unsupported arithmetic")
        left, right = visit(node.left, env), visit(node.right, env)
        if isinstance(node.op, ast.Mult):
            for p in left:
                blocked[p].update(right)
            for p in right:
                blocked[p].update(left)
        elif isinstance(node.op, ast.Div):
            # Includes the solver's branch at a near-zero denominator.
            forbid(right)
        elif not isinstance(node.op, (ast.Add, ast.Sub)):
            forbid(left | right)
        return left | right

    rules = graph["initializers"]
    all_states = set(graph["variable_types"])
    reserved = {f"state0_{k}" for k in rules}
    if any(
        reserved.intersection(r.get("public_initials", ()))
        or r.get("channel") in reserved
        for r in rules.values()
    ):
        raise ValueError("Ambiguous public initial names")
    algebraic = all_states - rules.keys()
    TopologicalSorter(
        {k: set(graph["sources"][k]) & algebraic for k in algebraic}
    ).prepare()
    order = TopologicalSorter(
        {k: r.get("state_initials", ()) for k, r in rules.items()}
    ).static_order()
    params = {k: {k} for k in free}
    initial = params.copy()
    states = {k: set() for k in all_states}
    for k in order:
        if k not in rules or f"state0_{k}" in formula["parameters"]:
            raise ValueError("Invalid initial reference")
        rule = rules[k]
        if rule.get("scope", "shared_training") != "shared_training":
            raise ValueError("Expected shared initialization rules")
        if rule["mode"] in {"map", "value"}:
            text = formula["initializers"][k]
            states[k] = visit(parser.parse(text, location=k).tree.body, initial)
        elif rule["mode"] != "observed_initial":
            raise ValueError("Unsupported initialization")
        initial[f"state0_{k}"] = states[k].copy()

    terms = {
        k: parser.parse(text, location=k) for k, text in formula["equations"].items()
    }
    # Every later state may depend on any coefficient ever reaching its
    # derivative. Algebraic substitutions can propagate this through feedback.
    env = params | states
    changed = True
    while changed:
        changed = False
        for k, expr in terms.items():
            for name in expr.symbols:
                if name in env and not env[name] <= states[k]:
                    states[k].update(env[name])
                    changed = True
    for item in terms.values():
        visit(item.tree.body, env)
    return blocked


def choose(spec: dict, free: list[str]) -> list[str]:
    """Pick a maximal conflict-free subset by lowest degree, then name."""
    g = spec["graph"]
    f = solver.validate_formula(g, spec["formula"])
    remaining = set(free)
    if len(free) != len(remaining) or not remaining <= f["parameters"].keys():
        raise ValueError("Unknown or repeated coefficient")
    edges = _conflicts(g, f, remaining)
    remaining = {p for p in remaining if p not in edges[p]}
    active = []
    while remaining:
        name = min(remaining, key=lambda p: (len(edges[p] & remaining), p))
        active.append(name)
        remaining.difference_update(edges[name] | {name})
    return sorted(active)


def profile(
    spec: dict,
    rows: list[dict],
    scales: dict[str, float],
    substeps: int,
    names: list[str],
) -> dict:
    """Fit one affine subset with all other parameters at their supplied starts.

    A finite shift in any selected direction gives an exact design column
    in real arithmetic. Retain only a directly replayed nonworsening result.
    """
    if sorted(names) != choose(spec, names):
        raise ValueError("Coefficients are not jointly affine")
    train = solver._rows(rows, "train")
    if (
        not scales
        or set(scales) != set(train[0].targets)
        or not all(np.isfinite(v) and v > 0 for v in scales.values())
        or type(substeps) is not int
        or substeps < 1
    ):
        raise ValueError("Require positive scales and a fixed integration grid")
    model = solver._Rollout(spec["graph"], spec["formula"], list(scales), substeps)
    records = [model.record(r) for r in train]
    y = [np.array([r.targets[k][1:] for k in scales]) for r in train]
    scale = np.array(list(scales.values()))[:, None]
    calls = 0

    def residual(point):
        nonlocal calls
        calls += 1
        result = model.run(records, point)
        return np.concatenate(
            [
                (
                    (v[:, 1:] - actual) / scale / np.sqrt(actual.size * len(train))
                ).ravel()
                for (v, _), actual in zip(result, y, strict=True)
            ]
        )

    params = spec["formula"]["parameters"]
    x = np.array([params[k] for k in model.parameters], dtype=float)
    baseline = residual(x)
    loss = float(baseline @ baseline)
    if not np.isfinite(loss):
        raise ArithmeticError("Nonfinite initial loss")
    out = {
        "parameters": params.copy(),
        "loss": loss,
        "before": loss,
        "status": "empty",
        "rank": 0,
        "rollouts": calls,
    }
    if not names:
        return out
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            columns = []
            indices = [model.parameters.index(k) for k in names]
            step = np.maximum(np.abs(x[indices]), 1.0)
            for i, dx in zip(indices, step, strict=True):
                shifted = x.copy()
                shifted[i] += dx
                columns.append(residual(shifted) - baseline)
            design = np.column_stack(columns)
            delta, _, rank, _ = np.linalg.lstsq(design, -baseline, rcond=None)
            point = x.copy()
            point[indices] += delta * step
            if not np.isfinite(point).all():
                raise ArithmeticError("Nonfinite candidate")
            actual = residual(point)
            error = float(actual @ actual)
            if not np.isfinite(error) or not np.allclose(
                actual, baseline + design @ delta, rtol=1e-7, atol=1e-9
            ):
                raise ArithmeticError("Profile differs from original-equation replay")
            out.update(rank=int(rank), status="unchanged")
            if error < loss:
                out.update(
                    loss=error,
                    status="replayed",
                    parameters=dict(zip(model.parameters, point.tolist(), strict=True)),
                )
    except (ArithmeticError, np.linalg.LinAlgError):
        out.update(status="fallback")
    return out | {"rollouts": calls}
