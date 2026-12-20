"""Ask which single new edge could correct a repeated waveform discrepancy."""

from __future__ import annotations

import itertools

import numpy as np

from scripts.orion_cycles.shoot import Shooting as Original
from scripts.orion_feedback.data import Event

from .dynamics import EDGES, HIGH, LOW
from .shoot import Shooting


def blocks(events: list[Event]) -> list[slice]:
    ends = np.cumsum([0] + [len(e.t) - 1 for e in events])
    return [slice(i, j) for i, j in itertools.pairwise(ends)]


def evidence(events: list[Event], curve: np.ndarray) -> list[dict]:
    """Compare repeated transient/phase errors at waveform-dependent locations."""
    result = []
    for e, b in zip(events, blocks(events), strict=True):
        y = e.y[1:]
        slope = np.gradient(e.y, e.t)[1:]
        err = curve[b] - y
        # RMS on the faster half of the observed waveform and local phase component.
        fast = abs(slope) >= np.median(abs(slope))
        rms = float(np.sqrt(np.mean(err[fast] ** 2)))
        phase = float(
            abs(slope @ err) / max(1.0e-12, np.linalg.norm(slope) * np.sqrt(len(err)))
        )
        result.append(
            {"fast_rms": rms, "phase_rms": phase, "flag": rms > 0.10 or phase > 0.05}
        )
    return result


def schedule_groups(events: list[Event]) -> list[int]:
    """Group identical interventions on the same grid, even with varied starts."""
    unique = {}
    return [unique.setdefault((tuple(e.t), tuple(e.u)), len(unique)) for e in events]


def transfer(r, z, slices, groups):
    """One-dimensional local gain corrected for old parameters, excluding each group."""
    a = np.zeros(max(groups) + 1)
    b = np.zeros_like(a)
    for g, block in zip(groups, slices, strict=True):
        a[g] += r[block] @ z[block]
        b[g] += z[block] @ z[block]
    ridge = 1.0e-4
    gain = float(np.clip(-a.sum() / (b.sum() + ridge), -4.0, 4.0))
    elsewhere = np.clip((a - a.sum()) / (b.sum() - b + ridge), -4.0, 4.0)
    improvements = -(2 * a * elsewhere + b * elsewhere**2)
    margin = max(1.0e-10, 1.0e-5 * float(r @ r))
    support = int(np.count_nonzero(improvements > margin))
    score = float(improvements.sum())
    return {
        "gain": gain,
        "group_drops": improvements.tolist(),
        "score": score,
        "support": support,
        "eligible": support >= 2 and score > margin and abs(gain) > 1.0e-6,
    }


def rank(events: list[Event], point, free, count=4) -> dict:
    """Project each derivative off the original fit tangent with bounded damping.

    All events already informed the parent. Leave-group gains here are a
    consistency screen, not independent error estimates.
    """
    p = np.array(point, float)
    sim = Original(events)
    y, j = sim.evaluate(p)
    flags = evidence(events, y)
    groups = schedule_groups(events)
    affected = {g for g, f in zip(groups, flags, strict=True) if f["flag"]}
    report = {"evidence": flags, "groups": groups, "proposals": [], "chosen": []}
    if len(affected) < 2:
        return report
    residual = sim.w * (y - sim.y)
    # Unit displacement is one tenth of the original parameter interval.
    width = (HIGH - LOW)[free] * 0.10
    design = sim.w[:, None] * j[:, free] * width
    u, s, vt = np.linalg.svd(design, full_matrices=False)
    projection = (vt.T * (s / (s * s + 0.02**2))) @ u.T
    slices = blocks(events)
    options = []
    for edge in EDGES:
        augmented = Shooting(events, edge)
        rates = sorted(
            {float(np.clip(p[0] * q, LOW[-2], HIGH[-2])) for q in (0.125, 0.5, 2.0)}
        )
        per = []
        for rate in rates:
            y0, tangent = augmented.evaluate(np.r_[p, rate, 0.0])
            if np.max(abs(y - y0)) > 1.0e-7:
                raise ValueError("New edge changes the zero-gain parent")
            col = sim.w * tangent[:, -1]
            correction = projection @ col
            z = col - design @ correction
            row = transfer(residual, z, slices, groups)
            row.update(
                {
                    "edge": edge,
                    "rate": rate,
                    "remaining_norm": float(np.linalg.norm(z)),
                    "raw_norm": float(np.linalg.norm(col)),
                }
            )
            report["proposals"].append(row)
            if row["eligible"]:
                # Start off zero so the new rate has a derivative. Restrict the
                # first simultaneous move in the old coordinates to a local one.
                alpha = min(
                    1.0,
                    0.35 / max(1.0e-12, np.linalg.norm(correction) * abs(row["gain"])),
                )
                gain = alpha * row["gain"]
                start = p.copy()
                start[free] = np.clip(
                    p[free] - gain * width * correction, LOW[free], HIGH[free]
                )
                per.append({**row, "start": np.r_[start, rate, gain].tolist()})
        if per:
            options.append(max(per, key=lambda x: x["score"]))
    report["chosen"] = sorted(options, key=lambda x: -x["score"])[:count]
    return report
