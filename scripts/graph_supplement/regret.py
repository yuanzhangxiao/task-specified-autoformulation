"""Sharp finite-set bounds from two frozen forecasts. For analysis only."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean

from scripts.graph_report.dataset import independent


def distance(f, g, scales):
    """Normalize disagreements by the identical fitting scales."""
    if not scales or f.keys() != g.keys() or f.keys() != scales.keys():
        raise ValueError("Mismatched forecasts or scales")
    return fmean(independent(f[k], g[k], scales[k]) for k in sorted(f))


def best(a, b, d):
    """Compute exact optima of a fixed pair and the segment joining them."""
    if not all(math.isfinite(v) and v >= 0 for v in (a, b, d)):
        raise ValueError("Need finite losses and separation")
    tol = 2e-11 * max(1, a, b, d)
    if abs(a + b - d) > 2 * math.sqrt(a) * math.sqrt(b) + tol:
        raise ValueError("Losses cannot arise from this pair")
    w = max(0.0, min(1.0, 0.5 + 0.5 * (a - b) / d)) if d else 0.5

    def blend(t):
        return max(0.0, (1.0 - t) * a + t * b - t * (1.0 - t) * d)

    return {
        "d": d,
        "fixed": min(a, b),
        "segment": blend(w),
        "mid": blend(0.5),
        "weight": w,
    }


def audit(view):
    """Give every event equal weight regardless of group size."""
    if not view:
        raise ValueError("Missing outcomes")
    rows = {}
    by = defaultdict(list)
    for k, q in sorted(view.items()):
        a, b = q["nmse"]["v3"], q["nmse"]["v4"]
        r = best(a, b, q["distance"])
        for key in ("nested", "risk"):
            if q["nmse"][key] != q["nmse"][q["choices"][key]]:
                raise ValueError("Wrong selection")
        by[q["fold"]].append((a, b, q["distance"]))
        rows[k] = r
    folds = {
        id_: best(*(fmean(col) for col in zip(*vals, strict=True)))
        for id_, vals in by.items()
    }
    bound = {"mid": fmean(v["mid"] for v in rows.values())}
    for k in ("fixed", "segment"):
        bound["event_" + k] = fmean(v[k] for v in rows.values())
        bound["fold_" + k] = fmean(folds[v["fold"]][k] for v in view.values())
    for k in ("risk", "nested"):
        bound[k] = fmean(v["nmse"][k] for v in view.values())
    return {"folds": folds, "events": rows, "mean": bound}
