"""Reconstruct the external trajectory and contrast table from curve samples."""

from __future__ import annotations

from math import sqrt

import numpy as np

from scripts.graph_completion import effects
from scripts.information_revision import comparison
from scripts.information_revision import recount as legacy


def _lobes(x, radius):
    i = int(np.argmax(abs(x[1:]))) + 1
    mid = 1 + (len(x) - 1) // 2
    a, b = (float(v[abs(v).argmax()]) for v in (x[1:mid], x[mid:]))
    y = float(x[i])
    seen = abs(y) > 2 * radius
    return {
        "index": i if seen else None,
        "half": ("early" if i < mid else "late") if seen else None,
        "early": a,
        "late": b,
        "value": y,
        "near_tie": abs(abs(a) - abs(b)) <= max(2 * radius, 0.05 * abs(y)),
    }


def _compare_shape(x, y, time, s, radius):
    radius = float(radius)
    a, b = (_lobes(v, radius) for v in (x, y))
    h = effects.peak(x, y, time, radius)
    both = h["observed"] and h["visible"]
    winner = "same" if a["value"] * b["value"] > 0 else "reversed"
    flip = a["half"] != b["half"]
    diff = (abs(b["value"]) - abs(a["value"])) / s
    return {
        "observed": a,
        "predicted": b,
        "scale": s,
        "threshold": float(2 * radius),
        "label": h["label"],
        "steps": h["steps"],
        "lag": h["lag"],
        "normalized_lag": h["lag"] / (time[-1] - time[0]) if both else None,
        "at_observed_peak": h["at_observed_peak"] if h["observed"] else None,
        "winning_sign": winner if both else None,
        "half_flip": flip if both else None,
        "clear_half_flip": flip
        if both and not a["near_tie"] and not b["near_tie"]
        else None,
        "magnitude_error": abs(diff),
        "magnitude_bias": diff,
        **{k + "_error": abs(abs(b[k]) - abs(a[k])) / s for k in ("early", "late")},
    }


def shape(truth, curve, var, radii):
    out = {}

    def add(axis, key, slots):
        calls = [curve[k]["forecast"] for k in slots]
        entry = {
            "supported": all(f["supported"] for f in calls),
            "primary": not any(f["curve"]["fallback"] for f in calls),
            "different_services": len({f["served"] for f in calls}) > 1,
            "targets": {},
        }

        def difference(x):
            return x[1] - x[0] if len(x) == 2 else x[0] - x[0, 0]

        for k, y in truth.items():
            a = difference(np.array([y[int(i)] for i in slots]))
            b = difference(np.array([f["curve"]["targets"][k] for f in calls]))
            entry["targets"][k] = _compare_shape(
                a, b, calls[0]["curve"]["time"], sqrt(var[k]), radii[k]
            )
        out.setdefault(axis, {})[key] = entry

    for slot in comparison.SLOTS:
        add("levels", slot, [slot])
    for axis, pairs in comparison.PAIRS.items():
        for pair in pairs:
            add(axis, "-".join(pair), pair)
    return out


def check(here, there):
    checks = [legacy._compare(here, there)]
    for key, line in here.items():
        other = there[key]
        for k in ("by_target", "decomposition", "shapes"):
            checks.append(effects.compare(line[k], other[k]))
        for slot, entry in line["events"].items():
            if entry["route"] != other["events"][slot]["route"]:
                raise ValueError("Changed operational route")
    return sum(n for n, _ in checks), max(d for n, d in checks)
