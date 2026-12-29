"""Immutable, bounded numerical work with replayed eligibility and protections."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_fitting import recovery
from scripts.model_discovery import inputs
from scripts.verification_feedback import solver

from . import audit, field, optimize


def _check(result: dict, actual: dict) -> None:
    """Never accept stored activity or a loss for a different trajectory."""
    if (
        actual["issues"]
        or result["issues"]
        or result["edges"] != actual["edges"]
        or any(
            not np.allclose(result[k], actual[k], rtol=1e-9, atol=1e-12)
            for k in ("loss", "per_event", "per_target")
            if k in result
        )
    ):
        raise ValueError("Training replay differs from receipt")


def parent(problem: inputs.Problem, row: dict) -> dict:
    """Bind the authenticated selected equation and recompute its training losses."""
    t = problem.data
    locked = row["fit"]
    model = locked["option"]["model"]
    base = field.build(t.brief, model, None)
    p = np.asarray(locked["result"]["theta"], float)
    lo, hi = field.bounds(base, t.data, False)
    if p.shape != lo.shape or np.any(p < lo) or np.any(p > hi):
        raise ValueError("Parent outside its parameter box")
    result = recovery.assess(t.brief, t.data, base, p)
    _check(locked["result"], result)
    review = audit.assess(t, problem.context, model, None, result)
    if (
        review["checks"] != row["assessment"]["checks"]
        or review["grade"] != row["assessment"]["grade"]
        or row["endorsed"]
        != bool(problem.context.program.covered and review["grade"] == "supported")
    ):
        raise ValueError("Cannot reproduce the binding evidence")
    return {
        "slot": "original",
        "source": "original",
        "model": model,
        "addition": None,
        "result": result,
        "review": review,
    }


def _deletion(t, model, result):
    """Removing a frozen added term is an activity check, not a necessity proof."""
    p = np.array(result["theta"][:-1])
    base = field.build(t.brief, model, None)
    try:
        raw = recovery.assess(t.brief, t.data, base, p)
    except optimize.FAILURES as exc:
        return {"issues": [type(exc).__name__], "change": None}
    return {
        "issues": raw["issues"],
        "change": raw["loss"] - result["loss"] if "loss" in raw else None,
    }


def _verify(t, model, addition, numeric):
    work = numeric["work"]
    if (
        numeric["addition"] != addition
        or work["cap"] != optimize.LIMIT
        or not 0 <= work["calls"] <= optimize.LIMIT
        or not 0 <= len(numeric["audits"]) == work["audits"] <= optimize.AUDITS
    ):
        raise ValueError("Fitting manifest differs from the registered slot")
    accepted = [v for v in numeric["audits"] if not v["issues"]]
    best = min(accepted, key=lambda v: v["loss"], default=None)
    if best != numeric["result"]:
        raise ValueError("Changed point selection")
    f = field.build(t.brief, model, addition)
    lo, hi = field.bounds(f, t.data, addition is not None)
    for v in accepted:
        p = np.asarray(v["theta"], float)
        if p.shape != lo.shape or (p < lo).any() or (p > hi).any():
            raise ValueError("Out of bounds")
        _check(v, recovery.assess(t.brief, t.data, f, p))


@dataclass(frozen=True)
class Ledger:
    problem: inputs.Problem
    root: Path
    plan: str
    verify: bool

    def attempt(
        self, slot: str, origin: str, anchor: dict, compare: list, addition: dict | None
    ) -> dict:
        """Reused fit points still face the actual rollout and every scientific test."""
        t = self.problem.data
        model = anchor["model"]
        start = anchor["result"]["theta"]
        if anchor["addition"] is not None:
            raise ValueError("One added function per graph")
        stamp = ids.content_hash(
            {
                "plan": self.plan,
                "slot": slot,
                "model": model,
                "start": start,
                "addition": addition,
                "source": origin,
            }
        )
        numerical = solver.cached(
            self.root / "fits",
            stamp,
            lambda: optimize.run(t.brief, t.data, model, start, addition),
            verify=self.verify,
        )
        if numerical["plan"] != stamp:
            raise ValueError("Substituted fit checkpoint")
        _verify(t, model, addition, numerical)
        result = numerical["result"]
        reasons = []
        item = {
            "slot": slot,
            "source": origin,
            "model": model,
            "addition": addition,
            "receipt": numerical[ids.DIGEST],
            "work": numerical["work"],
            "progress": numerical["progress"],
            "result": result,
            "review": None,
            "comparisons": {},
            "deletion": None,
        }
        if result is None:
            reasons.append("unqualified_fit")
        else:
            try:
                item["review"] = audit.assess(
                    t, self.problem.context, model, addition, result
                )
            except optimize.FAILURES as exc:
                reasons.append("unresolved_review_" + type(exc).__name__)
            if addition is not None:
                drop = _deletion(t, model, result)
                item["deletion"] = drop
                if abs(result["theta"][-1]) <= 1e-10 or (
                    not drop["issues"] and drop["change"] <= 1e-12
                ):
                    reasons.append("no_demonstrable_contribution")
            if item["review"] is not None:
                for prior in compare:
                    test = audit.compare(
                        prior,
                        item,
                        larger=addition is not None and prior["addition"] is None,
                    )
                    reasons.extend(test["reasons"])
                    item["comparisons"][prior["slot"]] = test
        return locks.plain(
            item | {"reasons": sorted(set(reasons)), "admissible": not reasons}
        )


def best(prior: dict, candidates: list) -> dict:
    """An ineligible trial can never replace the protected reference."""
    return min(
        [prior] + [v for v in candidates if v["admissible"]],
        key=lambda r: r["result"]["loss"],
    )
