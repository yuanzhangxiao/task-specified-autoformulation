"""Map scalar proposals to distinct, transferable directions for a joint refit."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from scripts.open_expansion import formula
from scripts.shape_arguments import operations as syntax
from scripts.shape_arguments import screen

from .evidence import Evidence
from .terms import checked, coordinate, normalize


@dataclass(frozen=True)
class Candidate:
    """One winner per operation and argument template, before deduplication."""

    index: int
    term: dict
    score: float
    full: float
    improved: int
    direction: np.ndarray

    def order(self):
        # Resolve numerical ties by a smaller argument and the input order.
        return (
            -round(self.score, 12),
            len(self.term["settings"]),
            screen.TEMPLATES.index(self.term["template"]),
            self.index,
            self.term["settings"][0] < 0,
            self.term["settings"],
        )

    def record(self) -> dict:
        return {
            "term": self.term,
            "score": self.score,
            "in_sample": self.full,
            "events_improved": self.improved,
        }


@lru_cache(maxsize=2048)
def _safe(op: str, template: str, tail: tuple) -> tuple[np.ndarray, float]:
    """Check every intermediate before evaluating candidates on the evidence."""
    keep = []
    center = 0.0
    for i, row in enumerate(screen.grid(template)):
        try:
            _, center = checked(op, template, tuple(map(float, row)) + tail)
        except (ValueError, ArithmeticError):
            continue
        keep.append(i)
    # Every argument in this menu vanishes at X = Y = 0.
    return np.array(keep, dtype=int), center


def _probes(x: np.ndarray, y: np.ndarray) -> dict:
    """Use one coordinate when the caller supplied a repeated driver."""
    single = np.array_equal(x, y)
    return {
        t: screen._probe_values(formula.compile_form(t), x, y)
        for t in screen.TEMPLATES
        if not single or "Y" not in t
    }


def _winner(info, shape, template, probes, tail, evidence) -> Candidate | None:
    op = info["operation"]
    keep, center = _safe(op, template, tail)
    info["trials"] += len(probes)
    info["unsafe"] += len(probes) - len(keep)
    if not len(keep):
        return None
    value, ok = screen._effects(shape.tree, probes[keep], tail[0] if tail else 0)
    info["unsafe"] += int(np.count_nonzero(~ok))
    if not ok.any():
        return None
    centered = value[ok] - center
    # A nominally constant operation, e.g. sin² + cos², can leave roundoff.
    # Do not let a free gain magnify that residue into a new mechanism.
    active = np.max(abs(centered), axis=1) > 1e-12 * max(1.0, abs(center))
    info["redundant"] += int(np.count_nonzero(~active))
    if not active.any():
        return None
    indices = keep[ok][active]
    scores = evidence.scores(centered[active])
    info["redundant"] += int(scores.redundant.sum())
    info["unidentified"] += int(scores.unsupported.sum())
    eligible = ~(scores.unsupported | scores.redundant)
    positive = eligible & (scores.score > 1e-12) & (scores.improved >= 2)
    info["no_repeated_gain"] += int(eligible.sum() - positive.sum())
    if not positive.any():
        return None
    grid = screen.grid(template)
    peak = max(np.round(scores.score[positive], 12))
    tied = np.flatnonzero(positive & (np.round(scores.score, 12) == peak))
    i = min(tied, key=lambda j: grid[indices[j], 0] < 0)
    return Candidate(
        info["index"],
        {
            "operation": op,
            "template": template,
            "settings": grid[indices[i]].tolist() + list(tail),
        },
        float(scores.score[i]),
        float(scores.full[i]),
        int(scores.improved[i]),
        scores.directions[i].copy(),
    )


def _menu(info: dict, probes: dict, evidence: Evidence) -> list[Candidate]:
    """Do not spend a separate slot for each scale of the same argument."""
    shape = formula.compile_form(syntax.bind(info["operation"], "X"))
    tails = tuple((v,) for v in screen.C_VALUES) if shape.parameters else ((),)
    info.update(
        trials=0,
        unsafe=0,
        redundant=0,
        unidentified=0,
        no_repeated_gain=0,
        equivalent=0,
        selected=0,
        best_fixed_score=None,
    )
    result = []
    for t, data in probes.items():
        if shape.parameters and t == screen.INTERACTION:
            continue  # C is already taken by the outer operation.
        valid = [
            v
            for tail in tails
            if (v := _winner(info, shape, t, data, tail, evidence)) is not None
        ]
        if valid:
            result.append(min(valid, key=Candidate.order))
    info["best_fixed_score"] = max(
        (v.score for v in result if v.term["template"] in screen.FIXED),
        default=None,
    )
    info["templates"] = len(result)
    if result:
        info["status"] = "scored"
    elif info["unsafe"] == info["trials"]:
        info["status"] = "no_safe_setting"
    elif info["redundant"] + info["unsafe"] == info["trials"]:
        info["status"] = "redundant"
    else:
        info["status"] = "insufficient_gain_across_events"
    return result


def rank(
    operations: list[str],
    x,
    y,
    residual,
    nuisance,
    groups,
    *,
    limit: int = 3,
    projection=None,
) -> dict:
    """Nominate centered corrections using whole training events only.

    Each response column has one signed gain shared across events. To require
    one gain across several outputs, stack those rows before calling. Optional
    projection maps local rate values to the stacked observations.
    """
    if not isinstance(operations, (list, tuple)) or type(limit) is not int or limit < 0:
        raise ValueError("Expected proposed operations and a nonnegative limit")
    x, y = coordinate(x), coordinate(y)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Expected a pair of aligned bounded vectors")
    evidence = Evidence.make(len(x), residual, nuisance, groups, projection)
    probes = None
    candidates, diagnostics, selected = [], [], []
    seen = set()
    for index, text in enumerate(operations):
        info = {"index": index}
        diagnostics.append(info)
        try:
            op = normalize(text)
        except ValueError:
            info.update(status="invalid_operation")
            continue
        info["operation"] = op
        if op in seen:
            info.update(status="duplicate_operation")
            continue
        seen.add(op)
        if evidence.status != "ready":
            info.update(status=evidence.status)
            continue
        if probes is None:
            probes = _probes(x, y)
        candidates.extend(_menu(info, probes, evidence))

    for c in sorted(candidates, key=Candidate.order):
        if any(abs(c.direction @ v.direction) > 1 - 1e-8 for v in selected):
            diagnostics[c.index]["equivalent"] += 1
        elif len(selected) < limit:
            diagnostics[c.index]["selected"] += 1
            selected.append(c)
    status = evidence.status
    if status == "ready":
        status = "ranked" if selected else "no_nomination"
    return {
        "status": status,
        "events": evidence.events,
        "nuisance_rank": evidence.q.shape[1],
        "ranked": [v.record() for v in selected],
        "diagnostics": diagnostics,
    }
