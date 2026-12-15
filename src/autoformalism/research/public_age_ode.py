"""Fit open-ended age ODE proposals through the restricted numerical engine.

Only the age scale and grouped observation rule are fixed. No library of
candidate equations, named compartments or prior parameter vectors is used.
"""

from __future__ import annotations

import ast
import re
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.grouped_incidence import Bands
from autoformalism.research.trajectory_function_fitting import (
    _Rollout,
    validate_formula,
)

PARSER = RestrictedParser(
    max_length=512,
    max_nodes=96,
    max_depth=22,
    max_integer_power=10,
    max_literal_magnitude=1e5,
)
FUNCTIONS = {"log", "exp", "sqrt", "sigmoid", "tanh"}
COEFFICIENTS = set("abcd")


def _read(text: str, where: str) -> tuple[str, set[str]]:
    """Normalize typographic operators. Never infer missing dependencies."""
    if len(text) > 512:
        raise ValueError("Long expression")
    text = text.strip().replace("\u2212", "-").replace("\u00d7", "*").replace("^", "**")
    if where in "xyz":
        text = re.sub(rf"^d(?:{where}|\({where}\))\s*/\s*dt\s*=\s*", "", text)
    elif where == "rate":
        text = re.sub(r"^(?:I|rate|output|incidence)(?:\(t\))?\s*=\s*", "", text)
    else:
        text = re.sub(rf"^{where[-1]}\(0\)\s*=\s*", "", text)
    text = re.sub(r"\b([xyz])\(\s*t\s*\)", r"\1", text)
    tree = PARSER.parse(text, location=where)
    for node in ast.walk(tree.tree):
        if isinstance(node, ast.Call) and node.func.id not in FUNCTIONS:
            raise ValueError("Unsupported function")
    return ast.unparse(tree.tree), set(tree.symbols)


def specification(reply: dict) -> dict:
    """Derive parameter names, graph edges and initializers from a reply."""
    states = reply["states"]
    names = {s["name"] for s in states}
    if not 1 <= len(states) <= 3 or names != set("xyz"[: len(states)]):
        raise ValueError("Expected distinct states x, then y, then z")
    equations = {"integral": "rate"}
    sources = {"integral": ["rate"]}
    initials = {"integral": "0"}
    params = set()
    for item in states:
        name = item["name"]
        init, symbols = _read(item["initial"], f"initial {name}")
        if not (
            init in COEFFICIENTS
            or isinstance(ast.parse(init, mode="eval").body, ast.Constant)
        ):
            raise ValueError("Initial value needs a number or coefficient")
        initials[name] = init
        params.update(symbols)
    rhs = {s["name"]: s["rhs"] for s in states} | {"rate": reply["output"]}
    for key, expression in rhs.items():
        equations[key], used = _read(expression, key)
        if extra := used - names - COEFFICIENTS - {"t"}:
            raise ValueError(f"Undeclared symbols {sorted(extra)}")
        sources[key] = sorted(used - COEFFICIENTS)
        params.update(used & COEFFICIENTS)
    reached = set(sources["rate"]) & names
    for _ in names:
        reached |= {s for n in reached for s in sources[n] if s in names}
    if reached != names:
        raise ValueError("Some states cannot influence the observation")
    graph = {
        "variable_types": dict.fromkeys(initials, "differential")
        | {"rate": "algebraic"},
        "sources": sources,
        "initializers": {n: {"mode": "shared_parameter"} for n in initials},
    }
    formula = validate_formula(
        graph,
        {
            "equations": equations,
            "parameters": dict.fromkeys(sorted(params), 1.0),
            "initializers": initials,
        },
    )
    return {"graph": graph, "formula": formula}


class Curve:
    """Compute age-band averages and check the sign on the numerical grid."""

    def __init__(self, spec: dict, stop: int, density: int):
        self.engine = _Rollout(spec["graph"], spec["formula"], ["integral", "rate"], 4)
        self.density = density
        row = SimpleNamespace(
            time=np.arange(stop * density + 1) / (20 * density),
            inputs={},
            auxiliaries={},
            targets={},
            covariates={},
        )
        self.record = self.engine.record(row)
        self.names = self.engine.parameters

    def rates(self, values: np.ndarray) -> np.ndarray:
        """The auxiliary integral uses centuries, so divide increments by 0.05."""
        [(obs, states)] = self.engine.run([self.record], values)
        if np.min(states) < -1e-9 or np.min(obs[1]) < -1e-9:
            raise ArithmeticError("Negative hidden state or rate")
        result = np.diff(obs[0, :: self.density]) * 20
        if np.any(result < -1e-9):
            raise ArithmeticError("Negative age average")
        return result


def starts(size: int, count: int, bounds: list[float]) -> list[np.ndarray]:
    """Fixed log-space starts shared by all models with the same dimension."""
    if size == 0:
        return [np.empty(0)]
    lo, hi = np.log(bounds)
    seq = qmc.Halton(size, scramble=False)
    seq.fast_forward(1)
    return [np.zeros(size), *list(lo + (hi - lo) * seq.random(count - 1))]


def fit(spec: dict, train: Bands, plan: dict) -> dict:
    """Estimate shape coefficients on training groups and profile out the level."""
    model = Curve(spec, train.start + len(train.cases), 10)
    lo, hi = np.log(plan["bounds"])
    size = len(model.names)

    def evaluate(x):
        r = model.rates(np.exp(x))
        scale = train.scale(r)
        if not 0 < scale < np.inf:
            raise ArithmeticError("No finite positive scale")
        residuals = train.residuals(r * scale)
        if not np.isfinite(residuals).all():
            raise ArithmeticError("Invalid objective")
        return residuals, scale

    def residuals(x):
        try:
            return evaluate(x)[0]
        except (ArithmeticError, ValueError):
            return np.full(len(train.cases), 1e7)

    runs = []
    for x in starts(size, plan["starts"], plan["bounds"]):
        if size:
            result = least_squares(
                residuals, x, bounds=(lo, hi), max_nfev=plan["max_nfev"]
            )
            if not result.success:
                continue
            x = result.x
        try:
            error, scale = evaluate(x)
        except (ArithmeticError, ValueError):
            continue
        runs.append(
            {
                "deviance": float(error @ error),
                "scale": scale,
                "params": dict(zip(model.names, np.exp(x).tolist(), strict=True)),
            }
        )
    if not runs:
        raise ArithmeticError("No valid converged start")
    return min(runs, key=lambda row: row["deviance"]) | {"converged": len(runs)}


def forecast(spec: dict, estimate: dict, stop: int) -> dict:
    """Reject unresolved solver discrepancies rather than scoring unstable fits."""

    def rates(density):
        curve = Curve(spec, stop, density)
        params = np.array([estimate["params"][name] for name in curve.names])
        return curve.rates(params) * estimate["scale"]

    coarse = rates(10)
    fine = rates(20)
    if not np.isfinite(fine).all() or not np.allclose(
        coarse, fine, rtol=1e-4, atol=1e-4
    ):
        raise ArithmeticError("Step refinement disagrees")
    return {"curve": fine.tolist(), "max_change": float(max(abs(coarse - fine)))}


def score(data: Bands, prediction: dict) -> dict:
    """Use deviance for ranking and report age-specific proportional errors."""
    r = np.array(prediction["curve"])
    predicted = data.expected(r) / data.exposure * 1e5
    pct = (predicted / data.observed - 1) * 100
    return {
        "observed": data.observed.tolist(),
        "predicted": predicted.tolist(),
        "deviance": float(np.sum(data.residuals(r) ** 2)),
        "signed_pct": pct.tolist(),
        "mape": float(np.mean(abs(pct))),
    }
