"""Rank revisions by what their first variations predict on the missed response."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from scripts.coupled_revision import influence, numeric, placement

from . import wiring


@dataclass
class Design:
    """Linear comparison on a common physical clock plus all other fitted events."""

    on: slice
    off: slice
    col: int
    peak: int
    rms: float
    extreme: float
    weights: np.ndarray

    @classmethod
    def make(cls, study, focus):
        start = 0
        slots = {}
        for q in study.rows:
            n = len(q["time"])
            slots[q["trajectory_id"]] = slice(start + focus["start"], start + n)
            if q["trajectory_id"] == focus["on"]:
                pos = q["time"].index(focus["peak_time"]) - focus["start"]
            start += n
        wt, _ = placement._layout(study.rows, study.team.law, study.sd, [])
        return cls(
            slots[focus["on"]],
            slots[focus["off"]],
            study.team.law.targets.index(focus["target"]),
            pos,
            focus["rms"],
            abs(focus["observed"]),
            wt / np.sqrt(len(study.rows)),
        )

    def apply(self, v):
        """Apply identical operators to a residual and a sensitivity column."""
        a = v[self.on, self.col] - v[self.off, self.col]
        if not 0 <= self.peak < len(a) or min(self.rms, self.extreme) <= 0:
            raise ValueError("Invalid response")
        n = v.shape[-1]
        return np.vstack(
            (
                a / (0.5 * self.rms * np.sqrt(len(a))),
                a[self.peak : self.peak + 1] / (0.2 * self.extreme),
                (v * self.weights[:, :, None]).reshape(-1, n),
            )
        )


def coordinates(study, grid, model, focus):
    """Narrow and wide refits start from training response sensitivities only."""
    base = study.team
    radii = base.ranges(model)
    for j in range(len(base.law.point), len(radii)):
        radii[j] = min(radii[j], 0.35 * abs(model["point"][j]))
    cols = np.flatnonzero(radii > 0).tolist()
    if not cols:
        return {"ranked": [], "jacobian": 0, "extra": 0}
    engine = numeric.Engine(numeric.bundle(base, model), grid["fit"], cols, radii[cols])
    try:
        y, jac = engine()
        design = Design.make(study, focus)
        v = design.apply(jac)
        r = design.apply((np.vstack(study.observations) - y)[:, :, None])[:, 0]
        norm = np.sum(v * v, axis=0)
        dot = v.T @ r
        gain = dot**2 / np.maximum(norm, 1e-30)
        ranked = [
            cols[i]
            for i in np.argsort(-np.round(gain, 12), kind="stable")
            if norm[i] > 1e-24
        ]
        detail = {"ranked": ranked, "method": "paired_derivative"}
    except (ArithmeticError, np.linalg.LinAlgError):
        detail = {"ranked": cols, "method": "derivative_unresolved"}
    return detail | {
        "jacobian": engine.calls,
        "extra": engine.forward.calls if engine.forward else 0,
    }


def filtered(tau: np.ndarray, times: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """Exact knots of a zero-start first-order filter on piecewise linear input."""
    v = times[:, None] / tau[None, :]
    decay = np.exp(-v)
    rise = -np.expm1(-v)
    slope = np.where(v < 1e-5, v * (0.5 - v / 6 + v * v / 24), 1 - rise / v)
    drive = rise * signal[:-1, None] + slope * np.diff(signal)[:, None]
    level = np.zeros((len(signal), len(tau)))
    for j in range(len(times)):
        level[j + 1] = level[j] * decay[j] + drive[j]
    return level


def paths(study, proof, focus):
    """Check optional edges against declared paths before numerical screening."""
    source = focus["driver"]
    try:
        center = wiring.origin(study.team, source)
    except ValueError as exc:
        return [], {str(exc): len(wiring.KINDS) * len(study.team.law.ports)}
    extent = max(
        float(np.max(abs(np.asarray(r["inputs"][source], float) - center)))
        for r in study.rows
    )
    if extent <= 0:
        raise ValueError("An intervention needs a nonzero input")
    accepted, excluded = [], Counter()
    for j in range(len(study.team.law.ports)):
        for kind in wiring.KINDS:
            route = {
                "kind": kind,
                "driver": source,
                "port": j,
                "scale": extent,
                "origin": center,
            }
            try:
                wiring.admissible(
                    study.team, study.record, proof, route, focus["target"]
                )
            except ValueError as exc:
                excluded[str(exc)] += 1
            else:
                accepted.append(route)
    return accepted, dict(excluded)


def _scores(design, trace, rhs, route, direct, levels, taus, step):
    j = route["port"]
    norm = max(float(rhs @ rhs), 1e-30)
    kind = route["kind"]
    v = design.apply(trace.propagate(j, np.column_stack([direct, levels])))
    direct = v[:, :1]
    for i, tau in enumerate(taus):
        if kind == "direct" and i:
            break
        lag = v[:, i + 1 : i + 2]
        trial = {
            "direct": direct,
            "lag": lag,
            "difference": direct - lag,
            "both": np.column_stack((direct, lag)),
        }[kind]
        values, _, rank, _ = np.linalg.lstsq(trial, rhs, rcond=1e-8)
        if rank < len(values) or not np.isfinite(values).all():
            continue
        resid = rhs - trial @ values
        score = 1 - float(resid @ resid) / norm
        if not score > 1e-10:
            continue
        # Cover the least-squares gain and leave room in either direction.
        # Include a single-column scale if two effects nearly cancel.
        isolated = np.abs(trial.T @ rhs) / np.maximum(1e-30, np.sum(trial**2, axis=0))
        radius = 3 * np.maximum(abs(values), isolated)
        if not np.all((radius > 0) & (radius < 1e10)):
            continue
        start = np.zeros_like(values)
        if kind != "direct":
            radius = np.r_[radius, min(np.log(4.0), np.log(tau / step))]
            start = np.r_[start, np.log(tau)]
        yield {
            "route": route,
            "start": start.tolist(),
            "radii": radius.tolist(),
            "score": score,
            "linear_gains": values.tolist(),
            "tau": float(tau) if kind != "direct" else None,
        }


def shortlist(study, proof, grid, model, focus):
    """Keep one initial scale per structure before allocating nonlinear solves."""
    eligible, excluded = paths(study, proof, focus)
    result = {
        "excluded": excluded,
        "legal": len(eligible),
        "ranked": [],
        "attempts": [],
        "screen_replays": 0,
    }
    if not eligible:
        return result
    law = numeric.bundle(study.team, model)
    design = Design.make(study, focus)
    try:
        result["screen_replays"] = 1
        curve = numeric.Engine(law, grid["fit"])()
        trace = influence.trace(law, grid["fit"], curve)
        result["sensitivity_checks"] = trace.differences
        rhs = design.apply((np.vstack(study.observations) - curve.y)[:, :, None])[:, 0]
        step = max(float(s.dt.max()) for s in law.schedules) / grid["fit"]
        period = float(np.median([s.dt.sum() for s in law.schedules]))
        taus = np.geomspace(2 * step, max(4 * step, period), num=6)
        data = [wiring.signal(study.team, eligible[0], inputs(r)) for r in study.rows]
        levels = np.vstack(
            [filtered(taus, s.dt, x) for s, x in zip(law.schedules, data, strict=True)]
        )
        direct = np.concatenate(data)
        for route in eligible:
            values = list(
                _scores(design, trace, rhs, route, direct, levels, taus, step)
            )
            if values:
                result["ranked"].append(
                    max(values, key=lambda t: round(t["score"], 12))
                )
    except (ArithmeticError, np.linalg.LinAlgError):
        return result | {"diagnostic": "unresolved_local_response"}
    result["ranked"].sort(key=lambda t: -round(t["score"], 12))
    result["attempts"] = result["ranked"][:4]
    return result
