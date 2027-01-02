"""One immutable menu per local training scope, before either objective."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict

from scripts.feedback_paths.graph import Model
from scripts.function_revision import optimize
from scripts.graph_completion import offers
from scripts.graph_release import locks
from scripts.information_revision.intervals import Intervals
from scripts.robust_transfer import models

from . import edits, measured


def _prepare(problem, ev: Intervals, parent: Model, start: edits.Attempt):
    t = ev.t
    g = models.restore(t.brief, start.offer.seed.model)
    if not start.valid(t):
        return "unproved_projection"
    return offers.valid(problem, ev, parent, g)


def _family(problem, ev, parent, candidates, kind, counts, seen):
    chosen = []
    for i in candidates:
        counts[kind + "_proposals"] += 1
        if i.offer.kind != kind:
            raise ValueError("Foreign graph recipe")
        ident = i.offer.seed.identity()
        if ident in seen:
            counts["duplicate_seed"] += 1
            continue
        seen.add(ident)
        try:
            issue = _prepare(problem, ev, parent, i)
        except optimize.FAILURES as exc:
            issue = "setup_" + type(exc).__name__
        if issue:
            counts[issue] += 1
            continue
        chosen.append(i)
        if len(chosen) >= edits.LIMITS[kind]:
            break
    return chosen


def build(problem, ev, original, starts):
    """Retain qualified numerical seeds irrespective of earlier endpoint vetoes."""
    counts = Counter()
    seen = set()
    result = {k: [] for k in edits.LIMITS}
    base = []
    for entry in starts:
        try:
            base.append(edits.project_fixed(ev.t, entry))
        except optimize.FAILURES as exc:
            counts["projection_" + type(exc).__name__] += 1

    def assign(k, options):
        try:
            result[k] = _family(problem, ev, original, options(), k, counts, seen)
        except optimize.FAILURES as exc:
            counts[k + "_outside_" + type(exc).__name__] += 1

    assign(edits.FIXED, lambda: base)
    if result[edits.FIXED]:
        first = min(result[edits.FIXED], key=lambda a: (a.offer.score, a.origin))
        assign(edits.BEND, lambda: edits.bends(ev.t, first))
        assign(
            edits.EXCHANGE,
            lambda: sorted(
                edits.exchanges(ev.t, first), key=lambda a: (a.offer.score, a.origin)
            ),
        )
    assign(edits.MEASURED, lambda: measured.candidates(problem, counts))
    if len(seen) < sum(map(len, result.values())):
        raise ArithmeticError("Duplicate proposal")
    record = locks.plain(
        {
            "proposals": {k: [asdict(v) for v in items] for k, items in result.items()},
            "screen": dict(counts),
        }
    )
    return result, record
