"""One local menu, two optimizers, independently replayable qualifications."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.function_revision import optimize
from scripts.graph_completion import offers, review, search
from scripts.graph_release import locks
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import backup, models, solver
from scripts.verification_feedback import solver as cache

from . import admit, edits, fit, menu


def label(name: str, kind: str) -> str:
    if name not in fit.LOSSES or kind not in edits.LIMITS:
        raise ValueError("Unknown numerical stratum")
    return name + "." + kind


def stamps(method, design, attempt, reference, loss):
    """Keep search labels out of the numerical cache identity."""
    entry = {
        "method": method,
        "data": design,
        "loss": loss,
        "seed": attempt.offer.seed.identity(),
        "blocks": [asdict(b) for b in attempt.blocks],
        "thresholds": asdict(reference) if loss == "joint" else None,
    }
    return p.digest(locks.plain(entry))


def _work(run, rows):
    return {
        "slots": 1,
        "calls": run["work"]["calls"],
        "audits": len(rows),
        "unstable": run["work"]["unstable"],
        "refinements": sum(q["refinements"] for q in rows),
        "reviews": sum("review" in q for q in rows),
        "ablations": sum("removal" in q for q in rows),
    }


def _trial(judge, ref, attempt, name, index, plan, where, store, stamp, verify):
    t = judge.ev.t
    offer = attempt.offer
    run = cache.cached(
        store,
        stamp,
        lambda: fit.solve(t, offer, attempt.blocks, judge.waves, ref, name),
        verify=verify,
    )
    if run["plan"] != stamp or run["objective"] != name:
        raise ValueError("Different numerical work")
    solver._check(t, offer.seed, run)
    rows = []
    for j, raw in enumerate(run["audits"]):
        q = review.point(judge.problem, offer, raw, f"{index}.{j}")
        judge.qualify(q, offer)
        rows.append(q)
    cost = _work(run, rows)
    record = {
        "plan": plan,
        "slot": index,
        "objective": name,
        "source": offer.kind,
        "stamp": stamp,
        "receipt": run[p.SEAL],
        "status": run["status"],
        "work": cost,
        "endpoints": rows,
    }
    pin = p.save(
        where / "slots" / (index + ".json"), locks.plain(record), verify=verify
    )
    candidates = [q for q in rows if not q["rejected"] and q.get("admissible", True)]
    return candidates, pin, cost


def train(
    problem: Problem,
    folder: Path,
    previous: str,
    source: str,
    structure: dict,
    where: Path,
    store: Path,
    method: str,
    *,
    old=None,
    comparison=None,
    verify=False,
):
    """Reconstruct all earlier opportunities within this training scope only."""
    if (old is None) != (comparison is None):
        raise ValueError("Incomplete pair of incumbents")
    design, anchor, starts = admit.read_starts(
        problem, folder, previous, source, structure, old
    )
    t = problem.data
    ref = admit.reference(anchor, starts, comparison)
    chosen = {offers.CONTROL: anchor} | {
        label(loss, k): None for loss in fit.LOSSES for k in edits.LIMITS
    }
    spec = {
        "source": previous,
        "method": method,
        "design": design,
        "baseline": backup.name(old),
        "incumbent": backup.name(comparison),
        "reference": backup.name(ref),
        "warm_starts": [
            {
                "slot": v["slot"],
                "point": backup.name(v),
                "vetoed": not v.get("admissible", True),
            }
            for v in starts
        ],
    }
    if not ref:
        info = {
            "plan": p.save(where / "plan.json", spec, verify=verify),
            "comparable": False,
            "reason": "no_local_reference",
            "work": search.totals([]),
            "slots": {},
            "expenses": {},
        }
        return chosen, info | {
            "result": p.save(where / "results.json", info, verify=verify)
        }
    judge = admit.Judge.build(problem, structure, ref, old)
    reference = fit.Reference.measure(t, judge.waves, ref)
    attempts, screen = menu.build(
        problem, judge.ev, models.restore(t.brief, structure), starts
    )
    plan = p.save(
        where / "plan.json",
        locks.plain(
            spec
            | screen
            | {
                "limits": asdict(reference),
                "features": judge.captures,
            }
        ),
        verify=verify,
    )
    slots, expenses = {}, {}
    for name in fit.LOSSES:
        for kind, group in attempts.items():
            key = label(name, kind)
            if len(group) > edits.LIMITS[kind]:
                raise ArithmeticError("Menu budget exceeded")
            options, costs = [], []
            for i, attempt in enumerate(group):
                index = f"{key}-{i}"
                stamp = stamps(method, design, attempt, reference, name)
                rows, receipt, cost = _trial(
                    judge,
                    reference,
                    attempt,
                    name,
                    index,
                    plan,
                    where,
                    store,
                    stamp,
                    verify,
                )
                options.extend(rows)
                costs.append(cost)
                slots[index] = receipt
            chosen[key] = search.pick(problem, options)
            expenses[key] = search.totals(costs)
    total = search.totals(expenses.values())
    if (
        total["slots"] != len(slots)
        or total["calls"] > len(slots) * optimize.LIMIT
        or total["audits"] > len(slots) * optimize.AUDITS
        or any(
            expenses[label("joint", k)]["slots"]
            != expenses[label("levels", k)]["slots"]
            for k in edits.LIMITS
        )
    ):
        raise ArithmeticError("Mismatched local budgets")
    info = {
        "plan": plan,
        "work": total,
        "slots": slots,
        "expenses": expenses,
        "comparable": True,
        "choices": {k: v["slot"] if v else None for k, v in chosen.items()},
    }
    result = p.save(where / "results.json", info, verify=verify)
    return chosen, {k: v for k, v in info.items() if k != "slots"} | {"result": result}
