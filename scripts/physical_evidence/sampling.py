"""Choose sensor positions without consuming any additional observations."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .geometry import Panel, Space


def positions(
    clocks: list[np.ndarray],
    groups: list[str],
    fractions: tuple[float, ...] | None,
    *,
    pilot_size: int,
    pilot: bool,
) -> list[int]:
    """Use one event per distinct registered schedule, in digest order."""
    if not 0 < pilot_size < len(set(groups)) or len(groups) != len(clocks):
        raise ValueError("Insufficient distinct scheduled events")
    if fractions is not None and not (
        fractions and all(0 <= f <= 1 for f in fractions)
    ):
        raise ValueError("Invalid time fractions")
    order = sorted(set(groups))
    selected = order[:pilot_size] if pilot else order[pilot_size:]
    offsets = np.cumsum([0, *(len(c) for c in clocks)])
    indices = []
    for name in selected:
        k = groups.index(name)
        t = np.asarray(clocks[k], float)
        if (
            t.ndim != 1
            or len(t) < 2
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("Need increasing event clocks")
        local = (
            range(len(t))
            if fractions is None
            else [int(np.argmin(abs(t - t[0] - f * (t[-1] - t[0])))) for f in fractions]
        )
        if len(local) != len(set(local)):
            raise ValueError("Measurement fractions collide")
        indices.extend(int(offsets[k]) + j for j in local)
    return indices


def panel_at(traces: dict[str, np.ndarray], indices: list[int]) -> Panel:
    return Panel(tuple(Space.affine(name, x[indices]) for name, x in traces.items()))


def design(
    clocks: list[np.ndarray],
    groups: list[str],
    traces: dict[str, np.ndarray],
    *,
    pilot_size: int = 4,
    sizes: tuple[int, ...] = (1, 2, 4),
    grid: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
) -> dict:
    """Same sampling schedule for every nonpilot group. Earlier ties win."""
    target = next(iter(traces.values()))
    if target.ndim != 1 or any(
        len(x) != sum(map(len, clocks)) for x in traces.values()
    ):
        raise ValueError("Expected aligned traces and one proposed signal")
    base = positions(clocks, groups, (0.2, 0.5, 0.8), pilot_size=pilot_size, pilot=True)
    complete = positions(clocks, groups, None, pilot_size=pilot_size, pilot=False)
    panels = {}
    for k in sizes:
        if not 0 < k <= len(grid):
            raise ValueError("Invalid panel size")
        best = None
        for fractions in combinations(sorted(grid), k):
            try:
                ix = positions(
                    clocks, groups, fractions, pilot_size=pilot_size, pilot=False
                )
            except ValueError as exc:
                if str(exc) != "Measurement fractions collide":
                    raise
                continue
            p = panel_at(traces, ix)
            if p.blockage:
                continue
            score = float(p.distances(target[ix])[0, 1:].min())
            if best is None or score > best["separation"]:
                best = {
                    "separation": score,
                    "fractions": list(fractions),
                    "indices": ix,
                    "df": p.df.tolist(),
                }
        panels[str(k)] = best or {"reason": "no_separated_panel"}
    return {"pilot": base, "assessment": panels, "complete": complete}
