"""Compile an eligible fitted graph, preserving all nonedited input responses."""

from __future__ import annotations

import ast
from graphlib import TopologicalSorter

import numpy as np
from scipy.linalg import expm

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate
from autoformalism.research import trajectory_function_fitting as solver
from scripts.forecast_all import issue


def parent(bundle: dict) -> dict | None:
    """Obtain the already chosen numerical graph, never a better scoring alternative."""
    data = bundle["fit"]
    choice = data["order"][0]
    if choice == "protected_revision":
        m = bundle["strict"]["model"]
    elif choice == "original":
        m = bundle["parent"]["payload"]["choice"].get("model")
    elif choice in {"additional_fit", "saved_fit", "refined_checkpoint"}:
        m = data["continuation"]["selected"]["model"]
    else:
        return None
    if not m or "spec" not in m or "formula" not in m["spec"]:
        return None
    p = m.get("fit", m)
    return {
        "spec": m["spec"],
        "parameters": p["parameters"],
        "layout": data["layout"],
        "scope": data["channel_scope"],
        "source": choice,
    }


def _depends(node, coeff, isolated=frozenset()):
    """Reject non-affinity structurally, even for a locally flat function."""
    if isinstance(node, ast.Name):
        return node.id not in coeff
    if isinstance(node, ast.Constant):
        return False
    if isinstance(node, ast.UnaryOp):
        return _depends(node.operand, coeff, isolated)
    if isinstance(node, ast.BinOp):
        if (
            isinstance(node.op, ast.Pow)
            and isinstance(node.left, ast.Name)
            and node.left.id in isolated
            and isinstance(node.right, ast.Constant)
            and node.right.value == 2
        ):
            return True
        a, b = (
            _depends(node.left, coeff, isolated),
            _depends(node.right, coeff, isolated),
        )
        if (
            isinstance(node.op, (ast.Add, ast.Sub))
            or (isinstance(node.op, ast.Mult) and not (a and b))
            or (isinstance(node.op, ast.Div) and not b)
            or not (a or b)
        ):
            return a or b
    if isinstance(node, ast.Call) and not any(
        _depends(v, coeff, isolated) for v in node.args
    ):
        return False
    raise ValueError("Non-affine equation, no linear protection argument")


def _pure(g, f, params, pulse):
    """Return a closed set initialized at zero by the muted driver alone."""
    import casadi as ca

    if pulse is None or pulse["zero"] != 0:
        return set()
    key = pulse["driver"]
    pure = set()
    for name, rule in g["initializers"].items():
        if rule["mode"] == "observed_initial" or rule.get("state_initials"):
            continue
        if set(rule.get("public_initials", [])) - {key}:
            continue
        start = RestrictedParser().parse(f["initializers"][name], location="neutral")
        known = params | {key: 0.0}
        if any(
            isinstance(a, ast.Name) and a.id not in known for a in ast.walk(start.tree)
        ):
            continue
        if float(_translate(ca, start, known)) == 0.0:
            pure.add(name)
    while True:
        subset = {k for k in pure if set(g["sources"][k]) <= pure | {key}}
        if subset == pure:
            return subset
        pure = subset


def compile_graph(model: dict, *, pulse: dict | None = None) -> dict:
    """Form x' = A x + B u + c after eliminating the algebraic subgraph."""
    import casadi as ca

    spec, params = model["spec"], model["parameters"]
    g = spec["graph"]
    f = solver.validate_formula(g, spec["formula"])
    if set(f["parameters"]) != set(params):
        raise ValueError("Different fitted coefficients")
    target = model["layout"]["initial"]
    states = sorted(g["initializers"])
    for name in target:
        if g["initializers"].get(name) != {"mode": "observed_initial", "channel": name}:
            raise ValueError("Edit requires directly observed differential states")
    algebraic = set(g["variable_types"]) - set(states)
    forcing = sorted(
        set().union(*(set(d) for d in g["sources"].values())) - set(g["variable_types"])
    )
    if not set(forcing) <= set().union(
        *(model["layout"][k] for k in ("inputs", "auxiliaries", "covariates"))
    ):
        raise ValueError("Unrecognized forcing or time dependence")
    order = TopologicalSorter(
        {n: sorted(set(g["sources"][n]) & algebraic) for n in sorted(algebraic)}
    )
    pure = _pure(g, f, params, pulse)
    v = ca.SX.sym("v", len(states) + len(forcing))
    env = params | dict(zip(states + forcing, ca.vertsplit(v), strict=True))

    def build(name):
        expr = RestrictedParser().parse(f["equations"][name], location=name)
        _depends(expr.tree.body, params, pure)
        return _translate(ca, expr, env)

    for k in order.static_order():
        env[k] = build(k)
    rhs = ca.vertcat(*(build(k) for k in states))
    jac = ca.jacobian(rhs, v)
    nonlinear = ca.depends_on(jac, v)
    if nonlinear:
        latent = [i for i, s in enumerate(states) if s in pure]
        outer = [j for j in range(v.numel()) if j not in latent]
        if (
            not latent
            or ca.depends_on(jac[:, outer], v)
            or ca.depends_on(jac[latent, :], v)
        ):
            raise ValueError(
                "State-dependent coefficients outside a driver-only response"
            )
    mat, base = ca.Function("system", [v], [jac, rhs])(np.zeros(v.numel()))
    if nonlinear and np.any(np.asarray(base).ravel()[latent]):
        raise ValueError("Nonzero drive in the neutral block")
    mat = np.asarray(mat)
    dyn = mat[:, : len(states)]
    if not (np.all(np.isfinite(mat)) and np.all(np.isfinite(base))):
        raise ValueError("Invalid coefficients")
    if np.linalg.eigvals(dyn).real.max() > 1e-10:
        raise ValueError("Growing free mode")
    return {
        "states": states,
        "muted_only": pulse["driver"] if nonlinear else None,
        "isolated": sorted(pure) if nonlinear else [],
        "signals": forcing,
        "targets": target,
        "A": dyn.tolist(),
        "B": mat[:, len(states) :].tolist(),
        "c": np.asarray(base).ravel().tolist(),
        "initializers": g["initializers"],
        "rules": f["initializers"],
        "layout": model["layout"],
        "params": params,
    }


def initialize(m: dict, e: dict) -> np.ndarray:
    """Resolve causal initial expressions on measured starts only."""
    import casadi as ca

    issue.validate(m["layout"], e)
    scope = e["inputs"] | e["auxiliaries"]
    env = (
        m["params"]
        | e["initial"]
        | e["covariates"]
        | {k: v[0] for k, v in scope.items()}
    )
    rules = m["initializers"]
    order = TopologicalSorter(
        {n: r.get("state_initials", []) for n, r in rules.items()}
    )
    for name in order.static_order():
        rule = rules[name]
        if rule["mode"] == "observed_initial":
            value = env[rule["channel"]]
        else:
            parsed = RestrictedParser().parse(m["rules"][name], location="start")
            value = float(_translate(ca, parsed, env))
        env["state0_" + name] = value
    return np.asarray([env["state0_" + s] for s in m["states"]], float)


def transition(a: np.ndarray, h: float):
    """Exact state update under linearly interpolated forcing, singular A allowed."""
    n = len(a)
    aug = np.zeros((3 * n, 3 * n))
    aug[:n, :n] = a * h
    aug[:n, n : 2 * n] = np.eye(n) * h
    aug[n : 2 * n, 2 * n :] = np.eye(n)
    p = expm(aug)
    right = p[:n, 2 * n :]
    return p[:n, :n], p[:n, n : 2 * n] - right, right


def batch(m: dict, events: list[dict], *, neutral: dict | None = None) -> list[dict]:
    """Reach the output states with original coefficients, optionally one input off."""
    if m.get("muted_only") and (
        not neutral or neutral["driver"] != m["muted_only"] or neutral["zero"] != 0.0
    ):
        raise ValueError("This reduced affine graph is valid only at neutral input")
    a, b, c = map(np.array, (m["A"], m["B"], m["c"]))
    ix = [m["states"].index(k) for k in m["targets"]]
    cache = {}
    result = []
    for e in events:
        x = initialize(m, e)
        signals = (
            e["inputs"]
            | e["auxiliaries"]
            | {k: np.repeat(v, len(e["time"])) for k, v in e["covariates"].items()}
        )
        if neutral is not None:
            key = neutral["driver"]
            if key not in e["inputs"] or signals[key][0] != neutral["zero"]:
                raise ValueError("Different initial driver")
            signals[key] = np.full(len(e["time"]), neutral["zero"])
        u = (
            np.asarray([signals[k] for k in m["signals"]]).reshape(len(b[0]), -1)
            if m["signals"]
            else np.empty((0, len(e["time"])))
        )
        f = b @ u + c[:, None]
        trace = [x[ix]]
        for j, h in enumerate(np.diff(e["time"])):
            if h not in cache:
                cache[h] = transition(a, float(h))
            d, left, right = cache[h]
            x = d @ x + left @ f[:, j] + right @ f[:, j + 1]
            trace.append(x[ix])
        out = np.asarray(trace).T
        if not np.isfinite(out).all():
            raise ArithmeticError("Invalid linear rollout")
        result.append(dict(zip(m["targets"], out.tolist(), strict=True)))
    return result


def transfer(m: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replace just an input forcing, preserving output-to-state couplings.

    Write x = z + E r with E the injection at the measured differential
    coordinates and D their diagonal self-rates. Drive z' by (AE - ED) r.
    Then x' has the original couplings plus E (r' - Dr). Other equations
    continue to depend on the new output x, including downstream memory.
    """
    a = np.asarray(m["A"])
    idx = [m["states"].index(k) for k in m["targets"]]
    e = np.eye(len(a))[:, idx]
    return a, a @ e - e * np.diag(a)[idx], e.T
