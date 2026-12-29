"""Shortlist with coarse projections, then recheck every direction on all knots."""

from __future__ import annotations

import numpy as np

from scripts import function_arguments as args

from . import screen

SHORTLIST = 18
SLOTS = 3


def _rank(site: screen.Site, proposed: list) -> dict:
    (x, y, r, j, g, w), radius = site.projection()
    pool = args.rank(proposed, x, y, r, j, g, projection=w, limit=SHORTLIST)
    return pool | {"centers": len(x), "radius": float(radius)}


def negative(pool: dict) -> bool:
    """A completed unfavorable screen is evidence. A failed screen is not."""
    coarse = pool["coarse"]
    info = coarse["diagnostics"]
    return (
        coarse["status"] == "no_nomination"
        and not pool["unavailable"]
        and len(info) == len(screen.LIBRARY)
        and all(
            d["status"] in {"redundant", "insufficient_gain_across_events"}
            and d["trials"] > d["unsafe"]
            and not d["unidentified"]
            for d in info
        )
        and any(d["no_repeated_gain"] for d in info)
    )


def _column(site: screen.Site, term: dict):
    values = args.numerical(term, *site.levels.T)
    scale = float(np.max(np.abs(values)))
    if not np.isfinite(scale) or scale <= 1e-10:
        raise ValueError("No resolvable shape")
    return values / scale, scale


def nominate(site: screen.Site, proposed: list, *, previous=()) -> dict:
    """Rank by design-wise curve loss, excluding old directions after refitting."""
    panel = site.trace.panel
    pool = _rank(site, proposed)
    items, columns, unavailable = [], [], []
    for source in (*previous, *pool["ranked"]):
        term = source["term"]
        try:
            values, scale = _column(site, term)
        except (ArithmeticError, ValueError):
            unavailable.append(term)
            continue
        items.append({"term": term, "scale": scale, "prior": "events" in source})
        columns.append(values)
    ranked = []
    rejected = []
    if columns:
        projected = site.trace.project(site.target, np.column_stack(columns))
        distinct = screen.leftover(projected, panel.refit)
        seen = []
        base = panel.base()
        for j, item in enumerate(items):
            n = np.linalg.norm(distinct[:, j])
            if n <= 1e-9 * max(1e-10, np.linalg.norm(projected[:, j])):
                rejected.append(item | {"reason": "adjustable"})
                continue
            direction = distinct[:, j] / n
            if any(abs(p @ direction) > 1 - 1e-8 for p in seen):
                rejected.append(item | {"reason": "same_direction"})
                continue
            seen.append(direction)
            if item.pop("prior"):
                continue
            try:
                scores = panel.scores(projected[:, j : j + 1])
                checks = screen.compare_all(base, scores)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                unavailable.append(item["term"])
                continue
            ranked.append(
                item
                | {
                    "events": scores.tolist(),
                    "mean": float(np.mean(scores)),
                    "checks": checks,
                    "eligible": screen.verdict(checks),
                }
            )
    ranked.sort(key=lambda r: round(r["mean"], 12))
    return {
        "coarse": pool,
        "ranked": ranked,
        "unavailable": unavailable,
        "redundant": rejected,
    }


def allocation(site: screen.Site, pool: dict, source: str) -> list[dict]:
    """Only a distinct repeated advantage may spend a nonlinear fit."""
    return [
        {
            "source": source,
            "addition": {
                "target": site.target,
                "axes": site.axes,
                "term": row["term"],
                "scale": row["scale"],
            },
        }
        for row in pool["ranked"]
        if row["eligible"]
    ]


def late(library: list[dict], fresh: list[dict]) -> list[dict]:
    """Retain the same ceiling if replies are absent, invalid or redundant."""
    return (fresh + library[SLOTS:])[:SLOTS]
