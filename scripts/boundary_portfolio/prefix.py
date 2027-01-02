"""Audit the scope of claims based on a pair of delivered forecasts.

The external schedules use linear interpolation. If the first unequal input
sample is at i, the forced histories agree through sample i - 1. Inspect that
full common segment, including the last shared knot. No endpoint used here
is visible to the fitting, selection or forecast code.
"""

from __future__ import annotations

from math import sqrt

import numpy as np

from scripts.information_revision import comparison as c

from . import confirm


def _expect(value):
    if not value:
        raise ValueError("Incomparable matched schedules or delivery")


def shared(left: dict, right: dict) -> int:
    """Length of the exactly shared input prefix on the sampled time grid."""
    t = left["time"]
    _expect(len(t) >= 2 and np.isfinite(t).all() and np.all(np.diff(t) > 0))
    _expect(all(left[k] == right[k] for k in ("time", "covariates", "initial")))
    first = len(t)
    for key in ("inputs", "auxiliaries"):
        a, b = left[key], right[key]
        _expect(a.keys() == b.keys())
        for name, x in a.items():
            y = b[name]
            _expect(len(x) == len(y) == len(t) and np.isfinite([x, y]).all())
            where = np.flatnonzero(np.asarray(x) != np.asarray(y))
            if where.size:
                first = min(first, int(where[0]))
    return first


def gap(a, b, length, var):
    """The maximum prefix gap in training SD, with no relative division by output."""
    _expect(length >= 0 and a.keys() == b.keys() == var.keys() and bool(var))
    if length == 0:
        return None
    deviations = []
    for name, v in var.items():
        x, y = np.asarray(a[name], float), np.asarray(b[name], float)
        _expect(x.shape == y.shape and x.ndim == 1 and len(x) >= length)
        _expect(
            np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(v) and v > 0
        )
        deviations.append(float(np.max(np.abs(x[:length] - y[:length]))) / sqrt(v))
    return max(deviations)


def audit(batch, truth, curve, var, primary):
    """Keep source identity distinct from empirical prefix agreement."""
    rows = []
    for axis, pairs in c.PAIRS.items():
        for a, b in pairs:
            n = shared(batch[a], batch[b])
            calls = [curve[q]["forecast"] for q in (a, b)]
            served = [f["served"] for f in calls]
            first, second = [f["curve"]["targets"] for f in calls]
            real = [{name: x[int(q)] for name, x in truth.items()} for q in (a, b)]
            if served[0] == served[1]:
                route = "primary" if served[0] == primary else "common_alternate"
            else:
                route = "mixed" if primary in served else "different_alternates"
            rows.append(
                {
                    "axis": axis,
                    "pair": a + "-" + b,
                    "service": route,
                    "shared": n,
                    "last_common_time": batch[a]["time"][n - 1] if n else None,
                    "forecast_sd": gap(first, second, n, var),
                    "reference_sd": gap(*real, n, var),
                }
            )
    return rows


def verify_shift(problem, batch, point, prior, corrected, primary, updated):
    """Check the promised shift only on deliveries from the two primary equations."""
    var = c.variances(problem.rows)
    rows = []
    shifts = {}
    for slot in sorted(batch):
        a, b = [v[slot]["forecast"] for v in (prior, corrected)]
        ok = (a["served"], b["served"]) == (primary, updated)
        item = {
            "slot": slot,
            "both_primary": ok,
            "max_effect_error_sd": None,
            "terminal_movement_sd": None,
            "displacement_error_sd": None,
            "all_time_bound_sd": None,
        }
        if ok:
            x, y = [v["curve"]["targets"] for v in (a, b)]
            shifts[slot] = {key: np.asarray(y[key]) - np.asarray(x[key]) for key in var}
            item.update(confirm.movement(problem, point, batch[slot], x, y))
        rows.append(item)
    for row in rows:
        slot = row["slot"]
        if row["both_primary"] and len(shifts) > 1:
            values = []
            for other in shifts.keys() - {slot}:
                _expect(batch[slot]["time"] == batch[other]["time"])
                values.append(
                    gap(shifts[slot], shifts[other], len(batch[slot]["time"]), var)
                )
            row["max_effect_error_sd"] = max(values)
    return rows
