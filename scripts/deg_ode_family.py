"""Codex's finite family of deterministic proposals for Autoformalism."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as af
from autoformalism.schemas.base import StrictSchema
from autoformalism.search.topology_compatibility import CompleteTrajectory
from scripts import deg_finite as renewal
from scripts.deg_simulation import Scenario

TAILS = ["q1", "q2", "q3", "q4"]
FORCING = {"mutation", "advantage", "pool", "supply"}
# lower, start, upper. Units are years, fractions and cell counts.
LIMITS = {
    "hit": (0.6, 1.0, 1.5),
    "growth": (0.45, 1.0, 1.45),
    "spread": (0.01, 0.65, 1.0),
    "cost": (0.005, 2.0, 80.0),
    "exponent": (0.2, 0.75, 2.0),
    "offset": (0.001, 0.12, 3.0),
    "scarce": (0.001, 0.4, 15.0),
    "strength": (0.005, 0.32, 1.5),
    "overlap": (0.001, 0.5, 3.0),
    "reach": (0.2, 1.6, 4.0),
}


class Proposal(StrictSchema):
    """No unconstrained strings enter equation construction."""

    cap: Literal[4, 6, 8]
    closure: Literal[
        "plain",
        "distance",
        "supply",
        "pair",
        "occupancy",
        "both",
        "intensity",
        "mixing",
        "range",
        "joint",
        "niche",
        "full",
    ]


def propose() -> list[Proposal]:
    """Expand the investigator's proposal into all admissible implementations."""
    return [
        Proposal(cap=k, closure=c)
        for c in Proposal.model_json_schema()["properties"]["closure"]["enum"]
        for k in (4, 6, 8)
    ]


def _gates(c: str, k: int) -> dict[str, str]:
    """Attenuation of competitive exchanges among rare, separated classes."""
    if c == "plain":
        return {}
    if c == "distance":
        return {"gap": "spread"}
    if c == "occupancy":
        return {f"present{j}": f"pool*p{j}/(scarce+pool*p{j})" for j in range(1, k + 1)}
    out = {"rich": "exp(exponent*log(supply))", "gap": "rich/(rich+cost)"}
    if c in ("intensity", "joint", "niche", "full"):
        out["rich"] = "exp(exponent*log(supply)-strength*log(0.1+4*max(0,advantage)))"
    if c in ("mixing", "joint", "full"):
        out["diversity"] = "1-(" + "+".join(f"p{i}**2" for i in range(k + 1)) + ")"
        out["coexist"] = "1/(1+overlap*diversity)"
    if c in ("range", "niche", "full"):
        for d in range(2, k + 1):
            out[f"range{d}"] = f"exp(exp(reach*log({d - 1}))*log(gap))"
    if c in ("pair", "both"):
        out["near"] = "rich/(rich+offset)"
    if c == "both":
        out.update(_gates("occupancy", k))
    return out


def _weight(c: str, i: int, j: int) -> str:
    """Use the same pair coefficient in both equations to conserve mass."""
    if c == "plain":
        return "drive"
    factors = []
    if c in ("both", "pair"):
        factors.append("near")
    if c in ("both", "occupancy"):
        factors.append(f"present{max(i, j)}")
    if c in ("mixing", "joint", "full"):
        factors.append("coexist")
    if c in ("range", "niche", "full") and abs(i - j) > 1:
        factors.append(f"range{abs(i - j)}")
    elif c != "occupancy" and abs(i - j) > 1:
        factors.append(f"gap**{abs(i - j) - 1}")
    if not factors:
        return "drive"
    return "(loss+gain*" + "*".join(factors) + ")"


def bind(eq: dict, initials: dict, parameters: dict) -> tuple[dict, dict]:
    """Admit only frozen states, forcings and parameters through the AF parser."""
    parser = RestrictedParser()
    sources = {}
    for key, text in eq.items():
        deps = parser.parse(text, location=key).symbols - set(parameters)
        if deps - set(eq) - FORCING:
            raise ValueError("Undeclared forcing")
        sources[key] = sorted(deps)
    graph = {
        "variable_types": {
            k: "differential" if k in initials else "algebraic" for k in eq
        },
        "initializers": {k: {"mode": "shared_parameter"} for k in initials},
        "sources": sources,
    }
    formula = {"equations": eq, "initializers": initials, "parameters": parameters}
    return graph, af.validate_formula(graph, formula)


def construct(spec: Proposal) -> tuple[dict, dict]:
    """Generate a conservative mutation and pairwise competition system."""
    k, c = spec.cap, spec.closure
    eq = {"u": "hit*mutation", "drive": "growth*advantage"}
    if c != "plain":
        eq.update(loss="min(0,drive)", gain="max(0,drive)")
    eq.update(_gates(c, k))
    initials = {f"p{i}": str(int(i == 0)) for i in range(k + 1)}
    for i in range(k + 1):
        incoming = f"u*p{i - 1}" if i else "0"
        outgoing = f"-u*p{i}" if i < k else ""
        terms = [f"({i - j})*p{j}*{_weight(c, i, j)}" for j in range(k + 1) if j != i]
        eq[f"p{i}"] = f"{incoming}{outgoing}+p{i}*(" + "+".join(terms) + ")"
    for i in range(1, 5):
        eq[f"q{i}"] = "+".join(f"p{j}" for j in range(i, k + 1))
    parser = RestrictedParser()
    symbols = set().union(*(parser.parse(v, location=n).symbols for n, v in eq.items()))
    return bind(eq, initials, {n: v[1] for n, v in LIMITS.items() if n in symbols})


@lru_cache(maxsize=256)
def row(case: Scenario, resolution: int = 4) -> CompleteTrajectory:
    """Deterministic input schedules. No reference cell fractions enter here."""
    if resolution < 1:
        raise ValueError("Positive samples per year required")
    t = np.arange(100 * resolution + 1) / resolution
    base = renewal.coefficients(case, "reproductive-lag", 100)
    grid = (np.arange(5200) + 0.5) / 52
    pool, _, mutation, noise, s = base.T
    values = {
        "mutation": 52 * mutation,
        "advantage": 52 * np.log1p(s),
        "pool": pool,
        "supply": np.maximum(1e-9, pool * mutation / noise),
    }
    return CompleteTrajectory(
        trajectory_id=case.name,
        time=t.tolist(),
        targets={},
        inputs={n: np.interp(t, grid, v).tolist() for n, v in values.items()},
        covariates={},
        auxiliaries={},
    )


def prediction(engine: af._Rollout, records: list, params: dict) -> np.ndarray:
    """Annual cumulative fractions with checks on every RK4 output state."""
    runs = engine.run(records, [params[k] for k in engine.parameters])
    p = np.stack([r[1] for r in runs])
    if p.min() < -1e-8 or np.max(abs(p.sum(axis=1) - 1)) > 1e-7:
        raise ArithmeticError("Lost simplex invariance")
    step = (p.shape[-1] - 1) // 100
    return np.stack([r[0].T[::step] for r in runs])
