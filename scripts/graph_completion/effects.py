"""Post-lock checks of paired intervention shapes and factorial error components."""

from __future__ import annotations

from math import fsum, isclose, isfinite
from sys import float_info

import numpy as np

from scripts.information_revision.comparison import PAIRS, mean

AXES = {
    "mean": (1, 1, 1, 1),
    "first": (-1, -1, 1, 1),
    "second": (-1, 1, -1, 1),
    "interaction": (1, -1, -1, 1),
}


def compare(here, external):
    """Compare a field or a tree and count all independently reproduced scalars."""
    if isinstance(here, dict):
        if not isinstance(external, dict) or here.keys() != external.keys():
            raise ValueError("Mismatched entry fields")
        children = [compare(v, external[k]) for k, v in here.items()]
    elif isinstance(here, list):
        if not isinstance(external, list) or len(here) != len(external):
            raise ValueError("Wrong number of items")
        children = [compare(a, b) for a, b in zip(here, external, strict=True)]
    elif type(here) in (float, int):
        if (
            type(external) not in (float, int)
            or not isfinite(here)
            or not isclose(here, external, abs_tol=2e-12, rel_tol=2e-11)
        ):
            raise ArithmeticError(f"Numerical disagreement {here} vs {external}")
        return 1, abs(here - external)
    elif here != external or type(here) is not type(external):
        raise ValueError(f"Different classification {here!r}, {external!r}")
    else:
        return 0, 0.0
    return sum(n for n, _ in children), max((d for _, d in children), default=0.0)


def radii(rows, variance):
    return {
        name: max(
            1e-8 * np.sqrt(s),
            64
            * float_info.epsilon
            * max(abs(v) for r in rows for v in r["targets"][name]),
        )
        for name, s in variance.items()
    }


def peak(contrast, estimate, time, radius):
    """Report both signs. The largest excursion can pick a different peak."""
    if (
        contrast[0] != 0
        or estimate[0] != 0
        or len(contrast) != len(time)
        or len(estimate) != len(time)
        or len(time) < 2
        or radius < 0
        or not np.isfinite([contrast, estimate, time]).all()
    ):
        raise ValueError("Need finite matched contrasts")
    a, b = np.array(contrast), np.array(estimate)
    i, j = (int(np.argmax(abs(z[1:]))) + 1 for z in (a, b))
    observed, visible = bool(abs(a[i]) > 2 * radius), bool(abs(b[j]) > 2 * radius)
    if observed and visible:
        state = (
            "absent_at_peak"
            if abs(b[i]) <= 2 * radius
            else ("same" if b[i] * a[i] > 0 else "reversed")
        )
    elif observed:
        state = "absent"
    else:
        state = "spurious" if visible else "both_negligible"
    return {
        "label": state,
        "radius": float(radius),
        "observed": observed,
        "visible": visible,
        "observed_peak": float(a[i]),
        "predicted_peak": float(b[j]),
        "at_observed_peak": float(b[i]),
        "observed_time": time[i] if observed else None,
        "predicted_time": time[j] if visible else None,
        "lag": time[j] - time[i] if observed and visible else None,
        "steps": j - i if observed and visible else None,
        "same_direction": bool(visible and a[i] * b[i] > 0) if observed else None,
        "signed_ratio": float(b[i] / a[i]) if observed else None,
    }


def shape(data, truth, radius):
    out = {}
    clock = data["0"]["forecast"]["curve"]["time"]
    for key, pairs in PAIRS.items():
        group = {}
        for i, j in pairs:
            left, right = [data[s]["forecast"] for s in (i, j)]
            results = {}
            for target, curve in truth.items():
                diff = np.subtract(curve[int(j)], curve[int(i)])
                pred = np.subtract(
                    right["curve"]["targets"][target], left["curve"]["targets"][target]
                )
                results[target] = peak(diff, pred, clock, radius[target])
            group[i + "-" + j] = {
                "both_primary": not (
                    left["curve"]["fallback"] or right["curve"]["fallback"]
                ),
                "same_served_equation": left["served"] == right["served"],
                "targets": results,
            }
        out[key] = group
    return out


def split(traces, scales):
    by_target = {}
    for k, variance in scales.items():
        u = np.asarray(traces[k])
        if (
            u.ndim != 2
            or u.shape[0] != 4
            or u.shape[1] < 2
            or variance <= 0
            or not np.isfinite(u).all()
        ):
            raise ValueError("Expected four aligned signals")
        by_target[k] = {
            name: float(np.mean(np.square(np.dot(a, u[:, 1:]) / 4)) / variance)
            for name, a in AXES.items()
        }
    return by_target, {k: mean(v[k] for v in by_target.values()) for k in AXES}


def decompose(responses, truth, variance, level):
    err = {
        k: [
            np.subtract(responses[str(i)]["forecast"]["curve"]["targets"][k], y)
            for i, y in enumerate(t)
        ]
        for k, t in truth.items()
    }
    terms, avg = split(err, variance)
    compare(fsum(avg.values()), level["nmse"])
    for axis, p in (("A", "first"), ("B", "second")):
        compare(4 * (avg[p] + avg["interaction"]), level["effects"][axis]["nmse"])
    return {"by_target": terms, "decomposition": avg}


def floors(truth, variance):
    """L2 projections onto the restrictions on the four-point factorial design."""
    parts, _ = split(truth, variance)
    cells = {
        k: {
            "omit_A": v["first"] + v["interaction"],
            "omit_B": v["second"] + v["interaction"],
            "omit_both": fsum(v[j] for j in ("first", "second", "interaction")),
            "additive": v["interaction"],
        }
        for k, v in parts.items()
    }
    return {
        "targets": cells,
        "aggregate": {
            k: mean(x[k] for x in cells.values()) for k in next(iter(cells.values()))
        },
    }


def same_extreme(rec):
    if not (rec["visible"] and rec["observed"]):
        return None
    return rec["observed_peak"] * rec["predicted_peak"] > 0
