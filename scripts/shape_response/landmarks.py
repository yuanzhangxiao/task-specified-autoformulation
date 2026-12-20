"""Prominent peaks, timing, and driver-specific support on whole events."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.signal import find_peaks

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash


def _start(t, u):
    """Earliest active segment, including a change on the first interval."""
    changes = np.flatnonzero(u != u[0])
    return None if not len(changes) else max(int(changes[0]) - 1, 0)


def _extrema(t, signal, threshold, sign, onset):
    v = np.asarray(signal)[onset:]
    peaks, meta = find_peaks(sign * v, prominence=threshold)
    return [
        {"time": float(t[onset + i]), "value": float(v[i]), "prominence": float(p)}
        for i, p in zip(peaks, meta["prominences"], strict=True)
    ]


def compare(
    time, observed, forecast, scale: float, *, onset: int = 0, part: float = 0.02
):
    """Both lists use exactly the *observed* resolution for retrospective scoring."""
    t, a, b = (np.asarray(x, float) for x in (time, observed, forecast))
    if (
        t.ndim != 1
        or t.shape != a.shape
        or a.shape != b.shape
        or not 0 <= onset < len(a) - 1
        or not np.all(np.isfinite([t, a, b]))
        or (np.diff(t) <= 0.0).any()
        or scale <= 0.0
        or not np.isfinite(scale)
        or not 0.0 < part < 1.0
    ):
        raise ValueError("Expected aligned finite trajectories and a positive scale")
    y = a[onset:]
    span = float(np.ptp(y))
    i = int(np.argmax(np.abs(y - y[0])))
    sign = 1 if y[i] >= y[0] else -1
    # A fixed relative prominence plus a robust local roughness estimate.
    second = np.diff(y, 2)
    rough = (
        float(np.median(np.abs(second - np.median(second))))
        if len(second) >= 12
        else 0.0
    )
    threshold = max(part * max(span, scale), 4.0 * rough)
    actual = _extrema(t, a, threshold, sign, onset)
    predicted = _extrema(t, b, threshold, sign, onset)
    window = max(2.0 * float(np.median(np.diff(t))), 0.05 * float(t[-1] - t[onset]))
    same = len(actual) == len(predicted)
    shifts = [v["time"] - w["time"] for v, w in zip(predicted, actual, strict=False)]
    peak_time = float(t[onset + i])
    j = onset + int(np.argmax(sign * (b[onset:] - b[onset])))
    dt = float(t[j] - peak_time)
    informative = span >= 0.05 * scale and len(actual) > 0
    return {
        "informative": informative,
        "start": float(t[onset]),
        "range": span,
        "direction": sign,
        "prominence": threshold,
        "window": window,
        "observed": actual,
        "predicted": predicted,
        "dominant_observed": peak_time,
        "dominant_predicted": float(t[j]),
        "dominant_error": dt,
        "dominant_height_error": float(b[j] - a[onset + i]),
        "count_ok": same,
        "ordered_shifts": shifts if same else None,
        "timing_ok": same and all(abs(x) <= window for x in shifts),
        "error": bool(
            informative
            and (not same or abs(dt) > window or any(abs(x) > window for x in shifts))
        ),
    }


def support(rows: list[dict]) -> list[dict]:
    """Require repeated changes with identical starts and all other forcing fixed.

    In this experiment the editable object is a one-sided pulse train that
    returns to a common baseline. Both increasing and decreasing pulses work.
    Other kinds of forcing require a different response vocabulary.
    """
    evidence = []
    for driver in sorted(rows[0]["inputs"]):
        values = [np.asarray(r["inputs"][driver], float) for r in rows]
        first = float(values[0][0])
        if any(u[0] != first or u[-1] != first for u in values):
            continue
        centered = np.concatenate(values) - first
        if (max(centered) > 0.0 and min(centered) < 0.0) or not np.any(centered):
            continue
        sign = 1 if max(centered) > 0 else -1
        groups = defaultdict(dict)
        pulses = {}
        for row, u in zip(rows, values, strict=True):
            design = inputs(row)
            t = np.asarray(row["time"])
            onset = _start(t, u)
            if onset is None:
                continue
            design["inputs"] = {
                k: v for k, v in design["inputs"].items() if k != driver
            }
            key = content_hash(design)
            shape = content_hash([row["time"], row["inputs"][driver]])
            name = row["trajectory_id"]
            groups[key][shape] = name
            pulses[name] = {
                "onset": onset,
                "shape": shape,
                "group": key,
                "area": float(np.trapezoid(sign * (u - first), t)),
            }
        support = max(map(len, groups.values()), default=0)
        if support >= 3:
            evidence.append(
                {
                    "driver": driver,
                    "zero": first,
                    "sign": sign,
                    "events": pulses,
                    "matched": support,
                    "area": max(p["area"] for p in pulses.values()),
                }
            )
    return evidence


def diagnose(rows: list[dict], curves: list[dict], scales: dict, driver: dict) -> dict:
    errors = defaultdict(lambda: defaultdict(set))
    measured = {}
    for r, out in zip(rows, curves, strict=True):
        key = r["trajectory_id"]
        info = driver["events"].get(key)
        if info is None:
            continue
        measured[key] = {}
        for y, obs in r["targets"].items():
            comp = compare(r["time"], obs, out[y], scales[y], onset=info["onset"])
            measured[key][y] = comp
            if comp["error"]:
                errors[y][info["group"]].add(info["shape"])
    counts = {y: max(map(len, groups.values())) for y, groups in errors.items()}
    return {
        "features": measured,
        "repeated": counts,
        "eligible": max(counts.values(), default=0) >= 2,
    }
