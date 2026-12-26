"""Necessary conditions for an exact fit with shared preparation.

The loss floor is over a superset of admissible trajectories. It cannot certify
a good model, and is never used to label a scientific requirement false.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import isotonic_regression

from scripts.feedback_paths.graph import Flow, Model, paths
from scripts.feedback_paths.public import Brief


@dataclass(frozen=True)
class Observations:
    nonnegative: frozenset[str]
    reversals: tuple[dict, ...]
    floors: dict[tuple[str, str], float]
    clean: bool


def monotone_floor(y: np.ndarray, sign: int, sd: float) -> float:
    """Least post-start NMSE under one weak order and known measured starts."""
    y = np.asarray(y, dtype=float)
    if sign not in (-1, 1) or y.ndim != 2 or not y.size or y.shape[1] < 2:
        raise ValueError("Need rectangular events and a monotonicity direction")
    if not np.isfinite(y).all() or not (0 < sd < np.inf):
        raise ValueError("Expected finite target data and positive fitting SD")
    loss = []
    for event in sign * y:
        best = np.maximum(event[0], isotonic_regression(event[1:]).x)
        loss.append(float(np.mean(((event[1:] - best) / sd) ** 2)))
    return float(np.mean(loss))


def observe(brief: Brief, rows: list[dict], *, clean: bool) -> Observations:
    """Analyze all events. Exact comparisons require a clean measurement contract."""
    if not rows or type(clean) is not bool:
        raise ValueError("Specify fitting observations and their measurement status")
    names = brief.keys
    safe = {y for y in brief.y if brief.task.domains[names[y]] != "unspecified"}
    for u in brief.u:
        if all(
            np.min((r["inputs"] | r["auxiliaries"] | r["covariates"])[names[u]]) >= 0
            for r in rows
        ):
            safe.add(u)
    floors = {}
    pairs = []
    for y in brief.y:
        obs = np.asarray([r["targets"][names[y]] for r in rows])
        sd = float(np.std(obs))
        for label, sign in (("+", 1), ("-", -1)):
            floors[y, label] = monotone_floor(obs, sign, sd) / len(brief.y)
        if (
            not clean
            or len(brief.y) != 1
            or brief.task.initialization != "common_hidden_preparation"
        ):
            continue
        for i, j in combinations(range(len(rows)), 2):
            if any(
                rows[i][k] != rows[j][k]
                for k in ("time", "inputs", "auxiliaries", "covariates")
            ):
                continue
            delta = (obs[i] - obs[j]) / sd
            if abs(float(delta[0])) <= 1e-9:
                continue
            order = np.sign(delta[0]) * delta
            t = int(np.argmin(order))
            if order[t] < -1e-9:
                pairs.append(
                    {"target": y, "i": i, "j": j, "knot": t, "gap_sd": float(-order[t])}
                )
    return Observations(frozenset(safe), tuple(pairs), floors, clean)


def vanishes(f: Flow, state: str) -> bool:
    """Multiplication by zero, including factors transformed through zero."""
    return state in f.factors[1:] or (
        f.factors[:1] == (state,) and f.shape != "inhibit"
    )


def positive_factor(f: Flow, safe: set[str]) -> bool:
    """Sufficient condition for a nonnegative contribution before signs."""
    needed = f.factors[1:] if f.shape in ("hill", "inhibit") else f.factors
    return f.shape != "sin" and not f.free and set(needed) <= safe


def nonnegative(model: Model, obs: Observations) -> set[str]:
    """Prove invariance of an orthant for zero starts by testing boundary signs.

    Stocks are required to stay nonnegative. A zero initializer alone imposes
    no such domain. Eliminate unsupported boundary claims to a fixed point.
    """
    safe = set(obs.nonnegative) | {
        z for z, init in zip(model.z, model.hidden, strict=True) if init != "signed"
    }
    zeros = {z for z, init in zip(model.z, model.hidden, strict=True) if init == "zero"}
    while True:
        remove = {
            end[1:]
            for flow in model.flows
            for end in flow.effects
            if end[1:] in zeros & safe
            and not vanishes(flow, end[1:])
            and (end[0] == "-" or not positive_factor(flow, safe))
        }
        if not remove:
            return safe
        safe -= remove


def screen(model: Model, obs: Observations) -> dict:
    """Only exclude a structural class when the exact-data assumption applies."""
    safe = nonnegative(model, obs)
    fixed = {}
    for y, label in obs.floors:
        if all(
            end[0] == label and positive_factor(f, safe)
            for f in model.flows
            for end in f.effects
            if end[1:] == y
        ):
            fixed[y] = {"direction": label, "nmse_floor": obs.floors[y, label]}
    order = [
        v
        for v in obs.reversals
        if not any(
            set(route[1:-1]).intersection(model.z)
            for route in paths(model.edges, v["target"], v["target"])
        )
    ]
    bound = sum(h["nmse_floor"] for h in fixed.values())
    return {
        "monotone": fixed,
        "reversals": order,
        "lower_bound": bound,
        "excluded": obs.clean and (bool(order) or bound > 1e-14),
    }
