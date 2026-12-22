"""Training-only choice of equation and arguments using coupled forecast errors."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scripts.shape_screen import choice, diagnose, flow

from . import influence, numeric, system

BINS = 48
BLOCK = 6


def _layout(rows, law, sd, flags):
    """Equal target/event mass. Assign a quarter to recurrent discrepancies if any."""
    sizes = [len(r["time"]) for r in rows]
    ny = len(sd)
    weights = np.zeros((sum(sizes), ny))
    weights2 = np.zeros_like(weights)
    starts = {}
    first = 0
    for size, row in zip(sizes, rows, strict=True):
        starts[row["trajectory_id"]] = first
        weights[first + 1 : first + size] = 1 / ((size - 1) * ny)
        first += size
    for item in flags:
        idx = item["index"]
        if idx:
            weights2[
                starts[item["trajectory_id"]] + idx, law.targets.index(item["target"])
            ] = 1.0
    if weights2.any():
        weights = 0.75 * weights + 0.25 * len(rows) * weights2 / weights2.sum()
    return np.sqrt(weights) / sd, tuple((size - 1) * ny for size in sizes)


def _basis(x):
    norm = np.linalg.norm(x, axis=0)
    u, s, _ = np.linalg.svd(x / np.where(norm > 0, norm, 1.0), full_matrices=False)
    return u[:, s > s.max(initial=0.0) * 1e-10]


@dataclass
class Profile:
    curve: numeric.Forecast
    weights: np.ndarray
    basis: np.ndarray
    panel: choice.Panel | None
    residual: np.ndarray
    refit: list[int]
    costs: dict

    def weight(self, jac):
        return (jac * self.weights[:, :, None])[self.weights > 0]

    def project(self, v):
        return v - self.basis @ (self.basis.T @ v)


def profile(
    team: system.System,
    model: dict,
    parts: int,
    rows: list,
    sd: np.ndarray,
    flags: list,
) -> Profile:
    """A local numerical refit space independent of operation provenance."""
    law = numeric.bundle(team, model)
    curve = numeric.Engine(law, parts)()
    weights, sizes = _layout(rows, law, sd, flags)
    target = np.vstack(diagnose.arrays([row["targets"] for row in rows], law.targets))
    r = ((target - curve.y) * weights)[weights > 0]
    bounds = team.ranges(model)
    coords = np.flatnonzero(bounds > 0).tolist()
    costs = {"forward": 1, "jacobian": 0, "gradient_replays": 0}
    jac = np.empty((len(r), 0))
    if coords:
        engine = numeric.Engine(law, parts, coords, bounds[coords])
        y, c = engine()
        costs.update(
            jacobian=1, gradient_replays=engine.forward.calls if engine.forward else 0
        )
        if not np.allclose(y, curve.y, rtol=1e-9, atol=1e-9):
            raise ArithmeticError("Changed profile trajectory")
        jac = (c * weights[:, :, None])[weights > 0]
    length = np.linalg.norm(jac, axis=0)
    # Rank bounded single-column improvements. Clip any unaffordable move.
    a = jac.T @ r
    step = np.clip(a / np.maximum(length**2, 1e-30), -1.0, 1.0)
    gain = step * (2 * a - step * length**2)
    order = [coords[i] for i in np.argsort(-gain, kind="stable") if length[i] > 1e-12]
    basis = _basis(jac)
    panel = choice.Panel(r, sizes, jac) if len(sizes) >= 3 else None
    return Profile(
        curve, weights, basis, panel, r - basis @ (basis.T @ r), order, costs
    )


def block(
    order: list[int], existing: list[int], slot: int, addition: int | None
) -> list[int]:
    """Keep recent edits, then high-impact and rotating original coordinates."""
    kept = [] if addition is None else [addition]
    kept += list(reversed(existing))
    candidates = [k for k in order if k not in kept]
    fixed = min(2, len(candidates))
    kept += candidates[:fixed]
    pool = candidates[fixed:]
    size = BLOCK + (1 if len(kept) - fixed else 0)
    if pool:
        start = slot * max(1, (size - len(kept)) // 2) % len(pool)
        kept += (pool[start:] + pool[:start])[: max(0, size - len(kept))]
    return kept


def _axes(law, curve):
    slots = flow.slots(
        law,
        np.split(curve.levels, np.cumsum([len(q.signals) for q in law.schedules])[:-1]),
    )
    return {i: [i, *slots[name]] for i, name in enumerate(law.levels) if name in slots}


def coords(levels, axes):
    return np.column_stack([np.tanh((levels[:, i] - c) / s) for i, c, s in axes])


def _probes(x, y):
    return np.stack((x, y, x * x, y * y, x * y, x * x * y, x * y * y), axis=-1)


def _rank_site(law, prof, trace, j, columns):
    names = sorted(columns)
    if not names:
        return None
    pairs = list(combinations(names, 2)) or [(names[0], names[0])]
    args = {i: coords(prof.curve.levels, [columns[i]])[:, 0] for i in names}
    rows = []
    for i, k in pairs:
        values = _probes(args[i], args[k])
        w = prof.weight(trace.propagate(j, values))
        norm = max(float(prof.residual @ prof.residual), 1e-30)
        remaining = prof.project(w)
        # Only admit directions distinguishable from refitting.
        good = np.linalg.norm(remaining, axis=0) > 1e-8 * np.maximum(
            1e-12, np.linalg.norm(w, axis=0)
        )
        if not np.any(good):
            continue
        q = _basis(remaining[:, good])
        improvement = float(np.sum((q.T @ prof.residual) ** 2) / norm)
        rows.append(
            {
                "score": min(improvement, 1.0),
                "port": j,
                "axes": [columns[i], columns[k]],
                "probes": int(q.shape[1]),
            }
        )
    return max(rows, key=lambda q: round(q["score"], 12), default=None)


@dataclass
class Site:
    port: int
    axes: list
    positions: np.ndarray
    cloud: np.ndarray
    index: np.ndarray
    weighted: np.ndarray
    trace: influence.Transition
    prof: Profile
    receipt: dict

    def exact(self, values):
        return self.prof.weight(self.trace.propagate(self.port, values))


def select(
    team: system.System, model: dict, parts: int, profile: Profile, flags: list
) -> tuple[Site | None, dict]:
    law = numeric.bundle(team, model)
    a = _axes(law, profile.curve)
    if team.contract.neutral:
        # Neutral state and neutral controls are zero by construction.
        a = {
            i: [i, 0.0, float(np.max(abs(profile.curve.levels[:, i])))]
            for i in a
            if np.max(abs(profile.curve.levels[:, i])) > 1e-10
        }
    info = {
        "ports": len(law.ports),
        "ranking": [],
        "ask": False,
        "repeated": len(flags),
    }
    effective = np.linalg.norm(profile.residual)
    if not a or not law.ports or effective <= 1e-10:
        return None, info | {"reason": "no varying argument, location or residual"}
    trace = influence.trace(law, parts, profile.curve)
    info["local_differences"] = trace.differences
    for j, port in enumerate(law.ports):
        col = {k: a[k] for k in a if law.levels[k] in port.sources}
        item = _rank_site(law, profile, trace, j, col)
        if item is not None:
            info["ranking"].append(item)
    info["ranking"].sort(key=lambda q: -round(q["score"], 12))
    if not info["ranking"] or info["ranking"][0]["score"] <= 1e-12:
        return None, info | {"reason": "no residual direction after refitting"}
    top = info["ranking"][0]
    j, axes = top["port"], top["axes"]
    positions = coords(profile.curve.levels, axes)
    cloud, index, radius = influence.centers(positions, BINS)
    m = profile.weight(trace.binned(j, index, len(cloud)))
    w = profile.weight(trace.propagate(j, _probes(*positions.T)))
    test = {"passes": False}
    if profile.panel:
        test = choice.compare(
            profile.panel.base()["refit"], profile.panel.scores(w), profile.panel.floor
        )
    info.update(
        bins=len(cloud),
        cover_radius=radius,
        pair_test=test,
        ask=bool(flags) or test["passes"],
    )
    if not info["ask"]:
        info["reason"] = "no recurring error or paired advantage"
    return Site(j, axes, positions, cloud, index, m, trace, profile, info), info
