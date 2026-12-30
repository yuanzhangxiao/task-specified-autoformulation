"""Choose bounded, distinct candidate functions at one existing rate port."""

from __future__ import annotations

from itertools import product

import numpy as np

from scripts import function_arguments as arguments
from scripts.function_revision import competition, optimize, screen
from scripts.open_expansion import formula
from scripts.shape_arguments import operations
from scripts.shape_arguments import screen as grid
from scripts.shape_screen.choice import RIDGE, Panel

DUPLICATE = 1.0 - 1e-8
NOVEL = 0.99


def single_gain(panel: Panel, values: np.ndarray) -> np.ndarray:
    """All one-column design omissions in parallel, with every old coefficient fixed.

    Identical to Panel.scores with no adjustable old coefficients. Training sums
    are accumulated directly to avoid loss of significance in isolated designs.
    """
    if (
        values.ndim != 2
        or len(values) != len(panel.residual)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Unaligned or nonfinite directions")
    blocks = [
        (values[i:j], panel.residual[i:j])
        for i, j in zip(panel.bounds[:-1], panel.bounds[1:], strict=True)
    ]
    gram = [np.sum(x * x, axis=0) for x, _ in blocks]
    cross = [r @ x for x, r in blocks]
    out = []
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        for i, (x, r) in enumerate(blocks):
            g = sum(v for j, v in enumerate(gram) if i != j)
            a = sum(v for j, v in enumerate(cross) if i != j)
            gain = np.divide(a, g * (1 + RIDGE), out=np.zeros_like(a), where=g > 0)
            out.append(np.sum((r[:, None] - x * gain) ** 2, axis=0))
    return np.array(out)


def fixed_terms(ops: list[str], single: bool):
    """Signed gains permit a compact common grid. Keep both sum and difference."""
    for expr in ops:
        op = arguments.normalize(expr)
        shape = formula.compile_form(operations.bind(op, "X"))
        tails = [[v] for v in grid.C_VALUES] if shape.parameters else [[]]
        templates = ["A*X", "A*X**2"]
        if not single:
            templates.extend(("A*Y", "A*Y**2", grid.SUM, grid.PRODUCT))
        for template, s, tail in product(templates, grid.SCALES, tails):
            for head in [[s, s], [s, -s]] if template == grid.SUM else [[s]]:
                yield {"operation": op, "template": template, "settings": head + tail}


def _prior(rows):
    return [r["addition"]["term"] for r in rows if r["addition"]]


def _ordinary(site, ops):
    if not ops:
        return [], None
    try:
        pool = competition.nominate(site, ops)
        return [r["term"] for r in pool["ranked"] if r["eligible"]], None
    except optimize.FAILURES as exc:
        return [], type(exc).__name__


def _columns(site, kind, ops, prior):
    enriched, issue = _ordinary(site, ops)
    single = site.axes[0] == site.axes[1]
    terms = [*prior, *enriched, *fixed_terms(ops, single)]
    stats = {
        "source": kind,
        "normalized": list(ops),
        "eligible": len(enriched),
        "screen_issue": issue,
        "unusable": 0,
        "terms": 0,
    }
    seen = set()
    for i, term in enumerate(terms):
        key = (term["operation"], term["template"], tuple(term["settings"]))
        if key in seen:
            continue
        seen.add(key)
        attempted = i < len(prior)
        stats["terms"] += int(not attempted)
        try:
            values, scale = competition._column(site, term)
            if scale > 1e15:
                raise ValueError("Scale outside fitting domain")
        except optimize.FAILURES:
            if attempted:
                raise ValueError(
                    "Could not bind a previously attempted direction"
                ) from None
            stats["unusable"] += 1
            continue
        yield (
            {"term": term, "scale": scale, "source": "prior" if attempted else kind},
            values,
        )
    yield stats, None


def _directions(site, kind, ops, prior):
    """Project each arm independently to isolate the control from replies."""
    records, columns = [], []
    summary = {}
    for item, column in _columns(site, kind, ops, prior):
        if column is None:
            summary = item
            continue
        records.append(item)
        columns.append(column)
    panel = site.trace.panel
    empty = np.empty((len(panel.residual), 0))
    summary.update(nonadjustable=0, isolated=0)
    if not columns:
        return summary, [], empty
    projected = site.trace.project(site.target, np.column_stack(columns))
    x = screen.leftover(projected, panel.refit)
    norms = np.linalg.norm(x, axis=0)
    norm0 = np.linalg.norm(projected, axis=0)
    support = np.add.reduceat(projected**2, panel.bounds[:-1], axis=0)
    shared = (support > (norm0 * 1e-10) ** 2).sum(axis=0) >= 2
    distinct = norms > 1e-9 * np.maximum(1e-10, norm0)
    indices = np.flatnonzero(distinct & shared)
    kept = [records[i] for i in indices]
    summary["nonadjustable"] = sum(r["source"] == kind for r in kept)
    summary["isolated"] = int((distinct & ~shared).sum())
    if not kept:
        return summary, [], empty
    scores = single_gain(panel, projected[:, indices]).mean(axis=0)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite argument rank")
    for item, score in zip(kept, scores, strict=True):
        item["mean"] = float(score)
    return summary, kept, x[:, indices] / norms[indices]


def _rank(site, kind, ops, prior, library=None):
    summary, rows, d = _directions(site, kind, ops, prior)
    seen = [i for i, r in enumerate(rows) if r["source"] == "prior"]
    order = sorted(
        (i for i, r in enumerate(rows) if r["source"] == kind),
        key=lambda i: round(rows[i]["mean"], 12),
    )
    cosine = np.abs(d.T @ d)
    match = (
        None
        if library is None
        else np.minimum(1.0, np.abs(library.T @ d).max(axis=0, initial=0.0))
    )
    chosen = []
    novel = 0
    for i in order:
        if seen and float(np.max(cosine[i, seen])) > DUPLICATE:
            continue
        if match is not None:
            if match[i] > DUPLICATE:
                continue
            rows[i]["closest_library_cosine"] = float(match[i])
            novel += int(match[i] < NOVEL)
        seen.append(i)
        chosen.append(rows[i])
    summary.update(distinct=len(chosen), shortlist=chosen[: competition.SLOTS])
    if library is not None:
        summary["below_099"] = novel
    return summary, d


def nominate(site: screen.Site, slots: list, proposals: list[str]) -> dict:
    """Match up to three starts per arm. Reuse controls when the reply runs short."""
    library, basis = _rank(site, "library", list(screen.LIBRARY), _prior(slots))
    language, _ = _rank(site, "language", proposals, [], basis)
    chosen = library["shortlist"]
    extra = language["shortlist"][: len(chosen)]
    # Fill unused slots from the highest-ranked deterministic shortlist.
    proposed = extra + chosen[: len(chosen) - len(extra)]
    return {
        "profile": {"library": library, "language": language},
        "control": chosen,
        "alternative": proposed,
        "capacity": len(chosen),
        "new": len(extra),
    }


def addition(site: screen.Site, row: dict) -> dict:
    return {
        "target": site.target,
        "axes": site.axes,
        "term": row["term"],
        "scale": row["scale"],
    }
