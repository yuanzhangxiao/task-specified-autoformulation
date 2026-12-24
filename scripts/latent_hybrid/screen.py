"""Rank every permitted memory using measured errors and simulated drivers."""

from __future__ import annotations

import itertools
from collections import Counter

import casadi as ca
import numpy as np

from autoformalism.research.integrated_forecast import inputs
from scripts.coupled_revision import influence, numeric, placement, system
from scripts.phase_c_run import evidence

from . import graph


def exposures(series: np.ndarray, events: list[dict], taus: np.ndarray) -> np.ndarray:
    """First-order responses to linearly interpolated knot values."""
    if series.shape != (sum(len(q["time"]) for q in events),) or not events:
        raise ValueError("Driver alignment")
    if taus.ndim != 1 or not taus.size or not np.isfinite(taus).all() or min(taus) <= 0:
        raise ValueError("Expected positive finite timescales")
    z = np.zeros((len(series), len(taus)))
    start = 0
    for event in events:
        t = event["time"]
        a = np.diff(t)[:, None] / taus
        if not np.all(a > 0):
            raise ValueError("Clock must be strictly increasing")
        change = -np.expm1(-a)
        slope = 1 - change / a
        for j in range(len(t) - 1):
            i = start + j
            z[i + 1] = (
                z[i]
                + change[j] * (series[i] - z[i])
                + slope[j] * (series[i + 1] - series[i])
            )
        start += len(t)
    if start != len(series) or not np.isfinite(z).all():
        raise ValueError("Driver alignment")
    return z


def _sign(series) -> int:
    lo, hi = np.min(series), np.max(series)
    if not np.isfinite(series).all():
        return 0
    if lo >= 0 and hi > 0:
        return 1
    if hi <= 0 and lo < 0:
        return -1
    return 0


def _driver_coord(law, curve, events, name, x, u, e):
    names = law.levels
    col = names.index(name)
    if col < x.numel():
        if name not in law.targets:
            return None
        physical = curve.y[:, law.targets.index(name)]
    elif name in law.targets:
        sites = [
            j
            for j, p in enumerate(law.ports)
            if p.name == name and p.mode == "algebraic"
        ]
        return (e, sites[0], 1) if len(sites) == 1 else None
    else:
        physical = np.concatenate(
            [(q["inputs"] | q["auxiliaries"])[name] for q in events]
        )
    # In some representations signals and targets are in rescaled units.
    p = physical - physical.mean()
    internal = curve.levels[:, col]
    diff = internal - internal.mean()
    if p @ p <= 1e-18:
        return None
    slope = (p @ diff) / (p @ p)
    if not slope or not np.allclose(diff, slope * p, rtol=1e-8, atol=1e-10):
        return None
    if col < x.numel():
        return x, col, int(np.sign(slope))
    return u, col - len(names) + u.numel(), int(np.sign(slope))


def existing(record, law, curve, events) -> list[dict]:
    """Check both signed legs locally at training knots in the actual fitted field."""
    x, u = system.args(law.core)
    e = ca.SX.sym("probe", len(law.ports))
    f, y, _ = law.core(x, u, ca.SX(law.point), e)
    signals = np.vstack([s.signals for s in law.schedules]).T
    states = curve.levels[:, : x.numel()].T
    found = []
    for source, target in itertools.product(*graph.endpoints(record)):
        for h in graph.occupied(record, source, target):
            row = {"driver": source, "target": target, "state": h, "sign": 0}
            found.append(row)
            if h not in law.levels[: x.numel()] or source not in law.levels:
                continue
            details = _driver_coord(law, curve, events, source, x, u, e)
            if details is None:
                continue
            coords, idx, orient = details
            a = law.levels.index(h)
            b = law.levels.index(target)
            receiver = f[b] if b < x.numel() else y[law.targets.index(target)]
            j = ca.vertcat(
                orient * ca.jacobian(f[a], coords)[idx],
                ca.jacobian(receiver, x)[a],
                ca.jacobian(f[a], x)[a],
            )
            data = ca.Function(
                "legs", [x, u], [ca.substitute(j, e, ca.SX.zeros(e.numel()))]
            )
            left, right, decay = data(states, signals).full()
            if not all(np.isfinite(a).all() for a in (left, right, decay)):
                continue
            row.update(
                driver_sign=_sign(left),
                effect_sign=_sign(right),
                sign=(_sign(right) if _sign(left) == 1 else 0),
            )
            if np.allclose(decay, decay[0], atol=1e-12, rtol=1e-10) and decay[0] < 0:
                row["decay_time"] = -graph.clock(law, events) / float(decay[0])
    return found


def screen(study, proof: dict, model: dict, parts: int) -> dict:
    """Compute the first variation once per target at fixed parent coefficients."""
    team = study.team
    rows = study.rows
    events = [inputs(r) for r in rows]
    law = numeric.bundle(team, model)
    curve = numeric.Engine(law, parts)()
    transition = influence.trace(law, parts, curve)
    weights = placement._layout(rows, law, study.sd, [])[0] / np.sqrt(len(rows))
    residual = ((np.vstack(study.observations) - curve.y) * weights).ravel()
    dt = max(float(max(np.diff(s["time"]))) for s in events)
    span = float(np.median([s["time"][-1] - s["time"][0] for s in events]))
    taus = np.geomspace(dt, max(2 * dt, span), 9)
    sources, targets = graph.endpoints(study.record)
    paths = evidence.support(study.record)
    if paths is None:
        raise ValueError("An auditable graph is required")
    evidence_rows = existing(study.record, law, curve, events)
    blocks, usable = {}, {}
    for driver in sources:
        try:
            v, center, scale = graph.driver_values(team, law, curve, driver, events)
        except ValueError:
            continue
        blocks[driver] = exposures(v, events, taus)
        usable[driver] = (center, scale)
    offers = []
    reasons = Counter()
    for name in targets:
        try:
            idx = graph.port(team, name)
        except ValueError as error:
            reasons[str(error)] += len(sources)
            continue
        eligible = []
        for driver in sources:
            if driver not in blocks:
                reasons["constant_or_locked"] += 1
                continue
            try:
                graph.declaration(study.record, proof, graph.Link(driver, name, 1))
            except ValueError as error:
                reasons[str(error)] += 1
                continue
            eligible.append(driver)
        if not eligible:
            continue
        directions = transition.propagate(
            idx, np.column_stack([blocks[k] for k in eligible])
        )
        all_columns = (directions * weights[:, :, None]).reshape(residual.size, -1)
        for driver, columns in zip(
            eligible, np.hsplit(all_columns, len(eligible)), strict=True
        ):
            power = np.sum(columns**2, axis=0)
            if not np.isfinite(power).all() or max(power) < 1e-20:
                reasons["no_sensitivity"] += 1
                continue
            center, scale = usable[driver]
            proj = columns.T @ residual
            # Each sign competes only if supported by a nonzero local descent.
            for sign in (1, -1):
                scores = np.maximum(sign * proj, 0) ** 2 / np.maximum(power, 1e-20)
                j = int(np.argmax(scores))
                if scores[j] <= 1e-16:
                    continue
                offers.append(
                    {
                        "link": [driver, name, sign],
                        "center": center,
                        "scale": scale,
                        "gain": float(proj[j] / power[j]),
                        "tau": float(taus[j]),
                        "predicted_drop": float(scores[j]),
                        "prior_path": any(
                            f.source == driver and f.target == name and f.kind == "path"
                            for f in paths
                        ),
                        "port": idx,
                    }
                )
            reasons["screened"] += 1
    return {
        "offers": sorted(offers, key=lambda r: (-r["predicted_drop"], r["link"])),
        "existing": evidence_rows,
        "counts": dict(reasons),
        "times": taus.tolist(),
        "proxy_nmse": float(residual @ residual),
        "derivative_checks": transition.differences,
    }
