"""Train one complete selection menu on its own inputs, measurements and scales."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from scripts.discovery_llm import protocol as wire
from scripts.function_revision import optimize
from scripts.graph_release import locks
from scripts.information_revision.intervals import Intervals
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import backup, menu, models, solver
from scripts.robust_transfer.surgery import Seed
from scripts.verification_feedback import solver as work

from . import numeric, parallel, relays, review, trace
from .offers import CONTINUE, CONTROL, REPLACE, Offer

KINDS = (CONTROL, CONTINUE, *REPLACE)


def pick(p: Problem, choices: list[dict], *, criterion=None) -> dict | None:
    """Use a narrow complexity tie, preserving a supported interpretation first."""
    if not choices:
        return None
    if any(c["rejected"] or not c.get("admissible", True) for c in choices):
        raise ValueError("Ineligible selection")
    eligible = [c for c in choices if menu.supported(p, c)] or choices

    def score(c):
        return c["result"]["loss"] if criterion is None else criterion[c["source"]]

    loss = min(map(score, eligible))
    close = [c for c in eligible if score(c) <= loss + solver.tolerance(loss)]
    return min(
        close,
        key=lambda c: (
            solver.size(c),
            score(c),
            c["result"]["loss"],
            backup.identity(c),
            c["slot"],
        ),
    )


def _fit(cache, method, design, ev, offer, verify):
    key = wire.digest([method, design, offer.stamp])
    fit = work.cached(cache, key, lambda: numeric.solve(ev, offer), verify=verify)
    if fit["plan"] != key:
        raise ValueError("Changed optimizer receipt")
    solver._check(ev.t, offer.seed, fit)
    return fit


def _menu(p, ev, d, old, seed):
    """The same algorithm creates a new set of offers on each complement."""
    proposals = {}
    notes = {}
    for kind in (CONTINUE, *REPLACE):
        try:
            if kind == CONTINUE:
                q, why = parallel.menu(p, ev, d, seed)
            else:
                q, why = relays.menu(p, ev, d, old, kind)
        except (ArithmeticError, RuntimeError) as exc:
            q, why = [], {"numerical_screen_failure_" + type(exc).__name__: 1}
        proposals[kind] = q
        notes[kind] = why
    return proposals, notes


def totals(stats):
    return {
        k: sum(v[k] for v in stats)
        for k in (
            "slots",
            "calls",
            "unstable",
            "audits",
            "refinements",
            "reviews",
            "ablations",
        )
    }


def train(
    p: Problem,
    structure: dict,
    folder: Path,
    cache: Path,
    method: str,
    *,
    incumbent: dict | None = None,
    verify=False,
):
    """Only full-data fits receive a fitted incumbent. Inner refits take a graph."""

    ev = Intervals(p.data)
    old = models.restore(p.data.brief, structure)
    if ev.impossible:
        raise ValueError("An omitted group cannot resolve identical inputs")
    d = trace.diagnose(ev, structure)
    baseline = None
    if incumbent is not None:
        if structure != incumbent["model"] or incumbent.get("addition") or not d.gaps:
            raise ValueError("Mismatched or ineligible incumbent")
        baseline = review.signal(ev, d, incumbent)
    design = wire.digest([p.data.brief.task.model_dump(mode="json"), p.data.rows])
    init = locks.plain(
        {
            "method": method,
            "design": design,
            "structure": structure,
            "program": asdict(p.context.program),
            "limits": [asdict(k) for k in p.context.limits],
            "anchor": backup.name(incumbent),
            "diagnosis": d.record(),
            "baseline": baseline,
        }
    )
    plan = wire.save(folder / "plan.json", init, verify=verify)
    candidates = {k: [] for k in KINDS}
    slots = {}
    costs = []

    def evaluate(kind: str, options: list[Offer]):
        for i, offer in enumerate(options):
            index = f"{kind}-{i}"
            if offer.kind != kind or index in slots:
                raise ValueError("Duplicate opportunity")
            fit = _fit(cache, method, design, ev, offer, verify)
            rows = []
            for j, raw in enumerate(fit["audits"]):
                q = review.point(p, offer, raw, f"{index}.{j}")
                if not q["rejected"]:
                    if incumbent is not None and kind != CONTROL:
                        q.update(review.audit(p, ev, d, incumbent, baseline, q, offer))
                    if q.get("admissible", True):
                        candidates[kind].append(q)
                rows.append(q)
            record = {
                "plan": plan,
                "slot": index,
                "offer": asdict(offer),
                "stamp": fit["plan"],
                "receipt": fit[wire.SEAL],
                "work": fit["work"],
                "endpoints": rows,
            }
            costs.append(
                {
                    "slots": 1,
                    "calls": fit["work"]["calls"],
                    "audits": len(rows),
                    "unstable": fit["work"]["unstable"],
                    "refinements": sum(q["refinements"] for q in rows),
                    "reviews": sum("review" in q for q in rows),
                    "ablations": sum("removal" in q for q in rows),
                }
            )
            slots[index] = wire.save(
                folder / "slots" / (index + ".json"), locks.plain(record), verify=verify
            )

    starts = numeric.cold(p.data, structure)
    evaluate(CONTROL, starts)
    ref = pick(p, candidates[CONTROL])
    warm = incumbent if incumbent is not None else ref
    base = Seed.parent(warm) if warm else starts[0].seed
    offerings, notes = _menu(p, ev, d, old, base)
    if len(offerings[CONTINUE]) > 12 or sum(len(offerings[k]) for k in REPLACE) > 12:
        raise ArithmeticError("Outside the registered menu")
    proposals = wire.save(
        folder / "menu.json",
        locks.plain(
            {
                "plan": plan,
                "structure": structure,
                "base": base.identity(),
                "screen": notes,
                "offers": {k: [asdict(v) for v in vs] for k, vs in offerings.items()},
            }
        ),
        verify=verify,
    )
    for k in (CONTINUE, *REPLACE):
        evaluate(k, offerings[k])
    picked = {k: pick(p, candidates[k]) for k in KINDS}
    votes = {k: v["slot"] if v else None for k, v in picked.items()}
    summary = {
        "plan": plan,
        "offers": proposals,
        "slots": slots,
        "choices": votes,
        "comparable": bool(d.gaps),
        "work": totals(costs),
    }
    if len(slots) > 26 or summary["work"]["calls"] > len(slots) * optimize.LIMIT:
        raise ArithmeticError("Overrun")
    pin = wire.save(folder / "results.json", locks.plain(summary), verify=verify)
    return picked, {"result": pin, "work": summary["work"], "comparable": bool(d.gaps)}
