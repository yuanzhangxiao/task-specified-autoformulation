"""Exact comparison of sets of systems when spending a fixed number of second searches.

The potential outcomes are fixed. No random seed or tie-breaking by system
name. Only the decision and training loss are used for the operational rules.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from math import comb, isfinite

MAX_ENUMERATION = 100_000


def top(weights: dict, count: int) -> dict:
    """Inclusion probabilities with a uniform draw among boundary ties."""
    if not 0 <= count <= len(weights):
        raise ValueError("Invalid count")
    if not count:
        return dict.fromkeys(weights, Fraction(0))
    cut = sorted(weights.values(), reverse=True)[count - 1]
    fixed = sum(w > cut for w in weights.values())
    tie = Fraction(count - fixed, sum(w == cut for w in weights.values()))
    return {k: tie if w == cut else Fraction(w > cut) for k, w in weights.items()}


def rules(training: dict) -> dict:
    """Commit to the three policies without taking potential outcomes as arguments."""
    if not training or any(
        set(v) != {"trigger", "training_loss"}
        or type(v["trigger"]) is not bool
        or type(v["training_loss"]) not in {float, int}
        or not isfinite(v["training_loss"])
        or v["training_loss"] < 0
        for v in training.values()
    ):
        raise ValueError("Expected only a trigger and finite nonnegative training loss")
    checks = {k: Fraction(row["trigger"]) for k, row in training.items()}
    count = int(sum(checks.values()))
    return {
        "trigger": checks,
        "training_loss": top(
            {k: row["training_loss"] for k, row in training.items()}, count
        ),
        "uniform": dict.fromkeys(training, Fraction(count, len(training))),
    }


def expected(p: dict, base: dict, after: dict) -> Fraction:
    return sum((1 - p[k]) * v + p[k] * after[k] for k, v in base.items())


def assess(training: dict, outcomes: dict, *, cap: int = MAX_ENUMERATION) -> dict:
    """Measure ranks on a fixed panel. Hindsight supplies only a reference."""
    choices = rules(training)
    if outcomes.keys() != training.keys():
        raise ValueError("Missing or extra potential outcome")
    n = len(training)
    count = int(sum(choices["trigger"].values()))
    before = {}
    after = {}
    for task, row in outcomes.items():
        if set(row) != {"stop", "spend"}:
            raise ValueError("Need both outcomes")
        for action, values in (("stop", before), ("spend", after)):
            x = row[action]
            losses = x["events"]
            if (
                not losses
                or any(
                    type(v) not in {float, int} or not isfinite(v) or v < 0
                    for v in losses.values()
                )
                or any(type(x[k]) is not bool for k in ("passed", "endorsed"))
                or (x["endorsed"] and not x["passed"])
            ):
                raise ValueError("Invalid potential outcome")
            values[task] = sum(Fraction(v) for v in losses.values()) / len(losses)
        if row["stop"]["events"].keys() != row["spend"]["events"].keys():
            raise ValueError("Unpaired schedules")
    gains = {k: before[k] - after[k] for k in before}
    policies = choices | {
        "stop": dict.fromkeys(training, Fraction(0)),
        "all": dict.fromkeys(training, Fraction(1)),
        "hindsight": top(gains, count),
    }
    summary = {}
    for name, p in policies.items():
        finding = {}
        for key in ("passed", "endorsed"):
            finding[key] = float(
                expected(
                    p,
                    {k: row["stop"][key] for k, row in outcomes.items()},
                    {k: row["spend"][key] for k, row in outcomes.items()},
                )
            )
        summary[name] = {
            "weights": {k: float(v) for k, v in p.items()},
            "mean": float(expected(p, before, after) / n),
            **finding,
        }
    size = comb(n, count)
    exact = None
    if size <= cap:
        thresholds = {
            k: sum(gains[t] * p[t] for t in gains) for k, p in choices.items()
        }
        wins = {k: {"better": 0, "equal": 0, "worse": 0} for k in choices}
        total = Fraction(0)
        distribution = []
        for subset in combinations(sorted(training), count):
            gain = sum((gains[t] for t in subset), Fraction(0))
            total += gain
            for k, x in thresholds.items():
                wins[k][
                    "better" if gain > x else "equal" if gain == x else "worse"
                ] += 1
            distribution.append(
                {
                    "extended": list(subset),
                    "mean": float((sum(before.values()) - gain) / n),
                }
            )
        if total / size != thresholds["uniform"]:
            raise ArithmeticError("Uniform allocation mismatch")
        exact = {"relative_to": wins, "schedules": distribution}
    return {
        "count": count,
        "size": size,
        "comparisons": exact,
        "gain": {k: float(v) for k, v in gains.items()},
        "policies": summary,
    }
