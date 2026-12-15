"""Revise a product observation in an age ODE using only fitted state paths."""

from __future__ import annotations

import ast
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq, least_squares, minimize

from autoformalism.research import public_age_ode as ode
from autoformalism.research import readout_discovery as rd
from autoformalism.research.grouped_incidence import Bands
from autoformalism.research.trajectory_function_fitting import (
    _Rollout,
    validate_formula,
)

GAP = 1e-7
VARIABLE = "memory"
TERMS = ("A", "B", "AB")
REJECT = (ValueError, ArithmeticError, RuntimeError)


def _factor(node: ast.AST, states: set[str]) -> str | None:
    """Identify a state or its complement as a unit, never by a name substring."""
    match node:
        case ast.Name(id=x) if x in states:
            return x
        case ast.BinOp(
            left=ast.Constant(value=1), op=ast.Sub(), right=ast.Name(id=x)
        ) if x in states:
            return x
    return None


def factors(spec: dict) -> list[str]:
    """Accept just terminal products of two distinct state factors."""
    graph, formula = spec["graph"], spec["formula"]
    validate_formula(graph, formula)
    sources = graph["sources"]
    states = set(graph["initializers"]) - {"integral"}
    if any({"rate", "integral"} & set(sources[k]) for k in states):
        raise ValueError("Nonterminal rate")
    root = ode.PARSER.parse(formula["equations"]["rate"], location="rate").tree.body
    if not isinstance(root, ast.BinOp) or not isinstance(root.op, ast.Mult):
        raise ValueError("Need a two-factor output")
    nodes = (root.left, root.right)
    names = {_factor(n, states) for n in nodes}
    if None in names or len(names) != 2:
        raise ValueError("Need two distinct state factors")
    return [ast.unparse(n) for n in nodes]


def shapes(spec: dict) -> dict[str, dict]:
    """Replace one multiplicative state factor by its square, retaining all edges."""
    states = set(spec["graph"]["initializers"]) - {"integral"}
    result = {"original": {"spec": spec, "edit": "unchanged"}}
    for key in sorted(states | {"rate"}):
        text = spec["formula"]["equations"][key]
        tree = ode.PARSER.parse(text, location=key).tree
        for node in ast.walk(tree):
            if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Mult):
                continue
            for attr in ("left", "right"):
                part = getattr(node, attr)
                name = _factor(part, states)
                if name is None:
                    continue
                square = ast.BinOp(left=part, op=ast.Pow(), right=ast.Constant(value=2))
                setattr(node, attr, square)
                rhs = ast.unparse(tree)
                setattr(node, attr, part)
                changed = deepcopy(spec)
                changed["formula"]["equations"][key] = rhs
                validate_formula(changed["graph"], changed["formula"])
                result[f"{key}-{name}-{len(result)}"] = {
                    "spec": changed,
                    "edit": f"{key} = {rhs}",
                }
    return result


def menu() -> list[list[str]]:
    """Reuse Orion's sparse terms and require a path from both original factors."""
    groups = []
    for support in rd.menu(("B",)):
        terms = ["".join(t).replace(rd.LAG, "A") for t in support]
        if "B" in "".join(terms):
            groups.append(terms)
    return groups


def expressions(pair: list[str], lag: int | None = None) -> dict[str, str]:
    terms = [f"({expr})" for expr in pair]
    if lag is not None:
        terms[lag] = VARIABLE
    a, b = terms
    return {"1": "1", "A": a, "B": b, "AB": f"{a} * {b}"}


def with_delay(spec: dict, factor: str, tau: float) -> dict:
    """Add a filter to a copy. Its initial state equals the driver's initial value."""
    child = deepcopy(spec)
    f, g = child["formula"], child["graph"]
    node = ode.PARSER.parse(factor, location="factor").tree.body
    name = _factor(node, set(g["initializers"]) - {"integral"})
    if name is None or not np.isfinite(tau) or tau <= 0:
        raise ValueError("Invalid filter")
    initial = f["initializers"][name]
    f["initializers"][VARIABLE] = initial if name == factor else f"1 - ({initial})"
    f["equations"][VARIABLE] = f"(({factor}) - {VARIABLE}) / {tau!r}"
    g["initializers"][VARIABLE] = {"mode": "shared_parameter"}
    g["variable_types"][VARIABLE] = "differential"
    g["sources"][VARIABLE] = [name, VARIABLE]
    return child


def _put_rate(spec: dict, expr: str) -> dict:
    child = deepcopy(spec)
    f, g = child["formula"], child["graph"]
    f["equations"]["rate"] = expr
    symbols = ode.PARSER.parse(expr, location="rate").symbols
    g["sources"]["rate"] = sorted(set(symbols) - f["parameters"].keys())
    validate_formula(g, f)
    return child


class Columns:
    """One restricted rollout integrates each instantaneous term before grouping."""

    def __init__(self, spec: dict, basis: list[str], stop: int, density: int = 10):
        augmented = deepcopy(spec)
        f, g = augmented["formula"], augmented["graph"]
        for i, expr in enumerate(basis):
            name = f"sum{i}"
            f["equations"][name] = expr
            f["initializers"][name] = "0"
            g["variable_types"][name] = "differential"
            g["initializers"][name] = {"mode": "shared_parameter"}
            symbols = ode.PARSER.parse(expr, location=name).symbols
            g["sources"][name] = sorted(set(symbols) - f["parameters"].keys())
        self.engine = _Rollout(g, f, [f"sum{i}" for i in range(len(basis))], 4)
        self.density = density
        grid = SimpleNamespace(
            time=np.arange(stop * density + 1) / (20 * density),
            inputs={},
            auxiliaries={},
            targets={},
            covariates={},
        )
        self.row = self.engine.record(grid)
        self.names = self.engine.parameters

    def run(self, params: np.ndarray) -> np.ndarray:
        [(obs, states)] = self.engine.run([self.row], params)
        values = np.diff(obs[:, :: self.density], axis=1).T * 20
        if np.min(states) < -1e-9 or np.min(values) < -1e-9:
            raise ArithmeticError("Negative state or grouped contribution")
        return values


def _weights(p: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Convex simplex fit. Solve the two-component case by a scalar root."""
    n = p.shape[1]
    if n == 1:
        return np.ones(1)
    if n == 2:
        diff = p[:, 1] - p[:, 0]

        def slope(w):
            return float((frequencies / ((1 - w) * p[:, 0] + w * p[:, 1])) @ diff)

        w = 0.0 if slope(0) <= 0 else 1.0 if slope(1) >= 0 else brentq(slope, 0, 1)
        return np.array([1 - w, w])

    def objective(w):
        q = p @ w
        return -frequencies @ np.log(q), -(frequencies / q) @ p

    fit = minimize(
        objective,
        np.full(n, 1 / n),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones(n),
        },
        options={"ftol": 1e-14, "maxiter": 200},
    )
    if not fit.success:
        raise ArithmeticError("Unresolved mixture fit")
    return fit.x / fit.x.sum()


def profile(data: Bands, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Optimize positive gains. Gap bounds suboptimality in log loss per case."""
    sl = slice(data.start, data.start + len(data.cases))
    design = columns[sl] * data.exposure[:, None] / 1e5
    if (design <= 0).any() or not np.isfinite(design).all() or data.cases.sum() <= 0:
        raise ArithmeticError("Need positive columns and nonempty counts")
    total = design.sum(axis=0)
    p = design / total
    f = data.cases / data.cases.sum()
    w = _weights(p, f)
    gap = max(0.0, float(max((f / (p @ w)) @ p) - 1.0))
    if not np.isfinite(w).all() or min(w) < 0 or gap > GAP:
        raise ArithmeticError("Conditional optimum not verified")
    gains = w * data.cases.sum() / total
    return data.residuals(columns @ gains), gains, gap


def _result(names, params, gains, gap, terms, error):
    return {
        "params": dict(zip(names, params.tolist(), strict=True)),
        "gains": dict(zip(terms, gains.tolist(), strict=True)),
        "deviance": float(error @ error),
        "gap": gap,
    }


def joint(spec: dict, pair: list[str], term: str, train: Bands, plan: dict) -> dict:
    """Jointly refit hidden trajectories and up to two rate terms."""
    if term == "none":
        fit = ode.fit(spec, train, plan)
        return fit | {"gains": {"product": fit["scale"]}, "gap": 0.0}
    basis = [spec["formula"]["equations"]["rate"], expressions(pair)[term]]
    model = Columns(spec, basis, train.start + len(train.cases))

    def residual(x):
        try:
            return profile(train, model.run(np.exp(x)))[0]
        except REJECT:
            return np.full(len(train.cases), 1e7)

    runs = []
    for x in ode.starts(len(model.names), plan["starts"], plan["bounds"]):
        if len(x):
            opt = least_squares(
                residual, x, bounds=np.log(plan["bounds"]), max_nfev=plan["max_nfev"]
            )
            if not opt.success:
                continue
            x = opt.x
        try:
            values = model.run(np.exp(x))
            error, gains, gap = profile(train, values)
        except REJECT:
            continue
        if gains[0] <= 0:
            continue
        runs.append(
            _result(model.names, np.exp(x), gains, gap, ["product", term], error)
        )
    if not runs:
        raise ArithmeticError("No joint fit retained the parent product")
    return min(runs, key=lambda row: row["deviance"]) | {"converged": len(runs)}


def _trigger(data: Bands, predicted: dict) -> list[int]:
    mu = data.expected(np.array(predicted["curve"]))
    r = (mu - data.cases) / np.sqrt(mu)
    return [
        i
        for i in range(len(r) - 1)
        if abs(r[i]) > 2 and abs(r[i + 1]) > 2 and r[i] * r[i + 1] > 0
    ]


def score(spec, pair, fit, train, stop, lag=None):
    """Compile the fitted expression, then verify against the integrated columns."""
    atoms = expressions(pair, lag) | {"product": spec["formula"]["equations"]["rate"]}
    # Keep fitted magnitudes out of the source text and normalize the rate expression.
    scale = max(fit["gains"].values())
    terms = [
        f"({k / scale!r}) * ({atoms[t]})" for t, k in fit["gains"].items() if k > 0
    ]
    compiled = _put_rate(spec, " + ".join(terms))
    pred = ode.forecast(compiled, {"scale": scale, "params": fit["params"]}, stop)
    fit_score = ode.score(train, pred)
    if not np.isclose(fit_score["deviance"], fit["deviance"], rtol=1e-4, atol=1e-4):
        raise ArithmeticError("Prediction and term integration disagree")
    return {
        "model": compiled,
        "scale": scale,
        "forecast": pred,
        "estimate": fit,
        "fit": fit_score,
    }


def fixed_slice(spec, params, pair, data, lag, tau, supports):
    """Compare all sparse gains on a single latent trajectory and lag."""
    if lag is not None:
        spec = with_delay(spec, pair[lag], tau)
    basis = expressions(pair, lag)
    model = Columns(spec, list(basis.values()), data.start + len(data.cases))
    vector = np.array([params[key] for key in model.names])
    values = model.run(vector)
    records = []
    for support in supports:
        terms = ["1", *support]
        r = {"lag": lag, "tau": tau, "terms": support}
        design = values[:, [list(basis).index(t) for t in terms]]
        try:
            err, gain, gap = profile(data, design)
            fit = _result(model.names, vector, gain, gap, terms, err)
            shares = data.expected(design @ gain)
            by_term = design[data.start :] * gain * data.exposure[:, None] / 1e5
            active = [
                t
                for t, w in zip(terms, by_term.sum(axis=0), strict=True)
                if w > shares.sum() * 1e-8
            ]
            covered = set("AB") <= set("".join(active))
            r |= {
                "estimate": fit,
                "active": active,
                "cost": len(active) - 1 + int(lag is not None),
                "status": "eligible" if covered else "inactive_path",
            }
        except REJECT as exc:
            r |= {"status": "unresolved", "reason": str(exc)}
        records.append(r)
    return records


def nominate(rows: list[dict]) -> dict | None:
    """Choose a simple train-only readout within 5% of the best eligible loss."""
    pool = [r for r in rows if r["status"] == "eligible"]
    if not pool:
        return None
    best = min(r["estimate"]["deviance"] for r in pool)
    near = [r for r in pool if r["estimate"]["deviance"] <= 1.05 * best + 1e-9]
    return min(
        near, key=lambda r: (r["cost"], r["estimate"]["deviance"], len(r["terms"]))
    )


def fixed_forecast(spec, pair, record, train, stop):
    """Recompile the fixed output from its selected support."""
    if record["status"] != "eligible":
        raise ValueError("Fixed proposal lost a required path or failed to fit")
    lag = record["lag"]
    if lag is not None:
        spec = with_delay(spec, pair[lag], record["tau"])
    return score(spec, pair, record["estimate"], train, stop, lag)


def reasons(row: dict, parent: dict) -> list[str]:
    """Require fitting protection and improvement on both selection age groups."""
    if "selection" not in row:
        return ["unresolved"]
    why = []
    if row["fit"]["deviance"] > 1.05 * parent["fit"]["deviance"]:
        why.append("fitting deviance")
    if row["selection"]["deviance"] > 0.95 * parent["selection"]["deviance"]:
        why.append("selection deviance")
    p = parent["selection"]["signed_pct"]
    for i, (x, y) in enumerate(zip(row["selection"]["signed_pct"], p, strict=True)):
        if abs(x) > abs(y):
            why.append(f"selection group {i + 1}")
    return why


def choose(rows: dict, parent: dict) -> str:
    """Only development scores can promote a revision."""
    pool = {k: v for k, v in rows.items() if not reasons(v, parent)}
    if not pool:
        return "parent"
    best = min(r["selection"]["deviance"] for r in pool.values())
    near = [k for k, v in pool.items() if v["selection"]["deviance"] <= 1.05 * best]
    return min(
        near, key=lambda k: (pool[k]["cost"], pool[k]["selection"]["deviance"], k)
    )
