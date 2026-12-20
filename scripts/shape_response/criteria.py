"""Apply identical training protections to every proposed response model."""

from __future__ import annotations

import itertools
from statistics import fmean

import numpy as np

from scripts.cross_response import measure
from scripts.forecast_all import graph, score

from . import landmarks


def stage(rows, curves, scales, d, domains):
    contract = {"external_inputs": sorted(rows[0]["inputs"]), "targets": sorted(scales)}
    active = landmarks.diagnose(rows, curves, scales, d)
    views = []
    losses = []
    for row, f in zip(rows, curves, strict=True):
        err = score.error(
            row, {"status": "forecast", "warnings": [], "predicted": f}, scales
        )
        losses.append(err["per_target"])
        views.append(
            {
                "trajectory_id": row["trajectory_id"],
                "time": row["time"],
                "observed": row["targets"],
                "predicted": f,
            }
        )
    by = {k: fmean(s[k] for s in losses) for k in sorted(scales)}
    pairs = measure.describe(contract, rows, {"curves": views}, scales)["contrasts"][
        "pairs"
    ]
    defects = {
        y: sum(int(f[y]["error"]) for f in active["features"].values()) for y in by
    }
    shifts = [
        abs(c["dominant_error"]) / c["window"]
        for f in active["features"].values()
        for c in f.values()
        if c["informative"]
    ]
    return {
        "nmse": fmean(by.values()),
        "per_target": by,
        "domains": graph.domain_issues(curves, domains),
        "losses": [fmean(values.values()) for values in losses],
        "pulses": active,
        "misses": defects,
        "changes": pairs,
        "timing": fmean(shifts) if shifts else None,
    }


def protected(rows, curves, baseline, scales, d):
    """Numerically check the algebraic protection on all matching schedules."""
    normalized = 0.0
    hits = 0
    for i, j in itertools.combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if (
            a["time"] != b["time"]
            or a["inputs"][d["driver"]] != b["inputs"][d["driver"]]
        ):
            continue
        hits += 1
        for k, sd in scales.items():
            delta = np.subtract(curves[i][k], curves[j][k])
            prior = np.subtract(baseline[i][k], baseline[j][k])
            normalized = max(normalized, float(np.max(abs(delta - prior)) / sd))
    return {"matching_schedule_pairs": hits, "max_change_sd": normalized}


def review(before, after, check):
    previous = {measure.key(v): v for v in before["changes"]}
    current = {measure.key(v): v for v in after["changes"]}
    if previous.keys() != current.keys():
        raise ValueError("Different set of response checks")
    lost = [
        list(k)
        for k in previous
        if any(previous[k][q] and not current[k][q] for q in ("adequate", "resolved"))
    ]
    reasons = []
    if after["domains"]:
        reasons.append("sampled_bound")
    if (
        any(
            v > before["per_target"][k] + 1.0e-10
            for k, v in after["per_target"].items()
        )
        or not after["nmse"] < before["nmse"]
    ):
        reasons.append("whole_event")
    if any(v > before["misses"][k] for k, v in after["misses"].items()) or sum(
        after["misses"].values()
    ) >= sum(before["misses"].values()):
        reasons.append("peak_count_or_timing")
    if check["max_change_sd"] > 1.0e-5:
        reasons.append("contrast_changed")
    if lost:
        reasons.append("previous_response")
    return {"reasons": reasons, "lost": lost, **check}


def report(stage):
    pairs = stage["changes"]
    return {k: v for k, v in stage.items() if k not in {"pulses", "changes"}} | {
        "resolved": sum(p["resolved"] for p in pairs),
        "pairs": len(pairs),
        "adequate": sum(p["adequate"] for p in pairs),
    }


def choose(trials, *, relax=False, include=lambda t: True):
    """First retain all previous successes, then prioritize the remaining defects.

    Two models matched for misses and number of resolved pairs are compared
    using mean training NMSE. A simpler candidate may replace the best by
    this criterion within a paired standard error. This is a preference,
    not a confidence statement about correlated trajectories.
    """
    allowed = {"previous_response"} if relax else set()
    eligible = {
        i: r
        for i, r in trials.items()
        if "review" in r and set(r["review"]["reasons"]) <= allowed and include(r)
    }
    if not eligible:
        return None

    def defects(i):
        e = eligible[i]["metrics"]
        return sum(e["misses"].values()), -e["resolved"]

    best = min(eligible, key=lambda k: (defects(k), eligible[k]["metrics"]["nmse"], k))
    a = np.array(eligible[best]["metrics"]["losses"])
    near = []
    for k, r in eligible.items():
        if defects(k) != defects(best):
            continue
        diff = np.array(r["metrics"]["losses"]) - a
        if np.mean(diff) <= np.std(diff, ddof=1) / np.sqrt(len(diff)) + 1.0e-12:
            near.append((r["complexity"], r["metrics"]["nmse"], k))
    return min(near)[-1]
