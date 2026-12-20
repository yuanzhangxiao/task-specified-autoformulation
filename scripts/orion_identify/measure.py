"""Score observed responses and numerical witnesses after the clean forecast lock."""

from __future__ import annotations

from itertools import combinations
from statistics import fmean, median

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_findings import replay
from scripts.graph_release import locks
from scripts.orion_cycles import model as m
from scripts.orion_feedback.data import prepare
from scripts.orion_selection.phase import _oriented

from . import solve


def event_error(t, y, curve, scale):
    """Post-initial MSE and signed peak timing in the original units."""
    t, y, curve = map(np.asarray, (t, y, curve))
    if (
        not scale > 0
        or len(t) < 2
        or curve[0] != y[0]
        or not np.all(np.diff(t) > 0)
        or not np.isfinite([t, y, curve]).all()
    ):
        raise ValueError("Invalid response, scale, grid or measured start")
    err = (curve[1:] - y[1:]) / scale
    record = {"nmse": float(err @ err / len(err)), "mean_signed_sd": float(err.mean())}
    for name, which in (("max", np.argmax), ("min", np.argmin)):
        i, j = [which(z[1:]) + 1 for z in (y, curve)]
        record[name + "_delay"] = float(t[j] - t[i])
        record[name + "_error_sd"] = float((curve[j] - y[i]) / scale)
    return record


def support(q, rows, scales):
    """Input distances on the union of relative-time knots, no target values."""

    def command(req):
        t = np.asarray(req["time"])
        return (
            (t - t[0]) / (t[-1] - t[0]),
            np.asarray(next(iter(req["inputs"].values()))),
            t[-1] - t[0],
        )

    t, u, duration = command(q)
    dist = []
    repeats = 0
    for r in rows:
        s, v, span = command(r)
        knots = np.union1d(t, s)
        delta = (np.interp(knots, t, u) - np.interp(knots, s, v)) / scales["input"]
        a, b = delta[:-1], delta[1:]
        dist.append(
            float(np.sqrt(np.sum((a * a + a * b + b * b) * np.diff(knots) / 3)))
        )
        repeats += int(span == duration and not np.any(delta))
    return {"identical_commands": repeats, "nearest_command_rms": min(dist)}


def issue(pool, near, q, rows):
    """Store every qualified curve. The diagnostic directory is never consulted."""
    target = pool["original"]["target"]
    scale = pool["original"]["scales"]
    values = {}
    for slot, model in pool.items():
        try:
            values[slot] = {"curve": m.predict(model, q)[target]}
        except (ValueError, ArithmeticError) as exc:
            values[slot] = {"failure": str(exc)}
    valid = [np.array(values[k]["curve"][1:]) for k in near if "curve" in values[k]]
    spread = [
        float(np.sqrt(np.mean(((a - b) / scale["output"]) ** 2)))
        for a, b in combinations(valid, 2)
    ]
    return {
        "values": values,
        "design": support(q, rows, scale),
        "near_count": len(valid),
        "near_max_rms_sd": max(spread, default=None),
    }


def evaluate(model, r, curve):
    out = event_error(
        r["time"], r["targets"][model["target"]], curve, model["scales"]["output"]
    )
    key, sd = model["target"], model["scales"]["output"]
    reference = replay.loop(model, inputs(r), inhibitor=True)
    out["dop853_gap_sd"] = replay.difference({key: curve}, reference, {key: sd})[key]
    out["dop853_nmse"] = float(
        np.mean(((reference[key][1:] - r["targets"][key][1:]) / sd) ** 2)
    )
    return out


def fitting(model, rows, sim, *, detail=False):
    """Independently replay and evaluate bound-aware first-order residuals."""
    target = model["target"]
    sd = model["scales"]["output"]
    point = np.array([model["parameters"][k] for k in m.NAMES])
    y, jac = sim.evaluate(point)
    residual = (y - sim.y) * sim.w
    jac = sim.w[:, None] * jac
    # Use coordinates as fractions of the coefficient box, not physical units.
    width = m.HIGH - m.LOW
    z = (point - m.LOW) / width
    g = width * (jac.T @ residual)
    contrast = model["structure"]["contrast"]
    if contrast["decay"] is not None:
        g[1] = 0.0
    projected = z - np.clip(z - g, 0, 1)
    records = {}
    for r in rows:
        q = inputs(r)
        values = m.predict(model, q)[target]
        records[r["trajectory_id"]] = evaluate(model, r, values)
    refit = fmean(r["nmse"] for r in records.values())
    rating = model["optimizer"]["selection"]
    if (
        abs(refit - model["training_nmse"]) > 1e-10
        or abs(float(residual @ residual) - rating["nmse"]) > 1e-10
    ):
        raise ValueError("Training objective disagrees with stored fit")
    summary = {
        "nmse": refit,
        "risk": rating["risk"],
        "coarse_nmse": rating["nmse"],
        "command_change": rating["command_change"],
        "plateau_penalty": rating["plateau_penalty"],
        "decay_per_time": float(point[1] / model["scales"]["time"]),
        "start_pairs": contrast["pairs"],
        "output_sd": sd,
        "converged": model["converged"],
        "projected_gradient_inf": float(np.max(np.abs(projected))),
        "near_faces": [
            n for n, x in zip(m.NAMES, z, strict=True) if min(x, 1 - x) <= 1.0e-6
        ],
        "dop853_gap_sd": max(v["dop853_gap_sd"] for v in records.values()),
        "dop853_nmse": fmean(v["dop853_nmse"] for v in records.values()),
        "worst_fitting_nmse": max(v["nmse"] for v in records.values()),
    }
    if detail:
        summary["events"] = records
    return summary


def diagnostic(rows, judge, source, record):
    """Compare raw and projected transports on the retained rows exclusively."""
    plan = record["screening"]
    _, _, scales, raw = prepare(rows)
    data, signs = _oriented(raw)
    evidence = solve.start_evidence(data)
    if plan != solve.change.seed("v4", source, scales, signs, evidence["decay"]):
        raise ValueError("Different informed starting point")
    # This possibly out-of-box map is used only to check algebra, never issued.
    transformed = source | {
        "orientation": signs,
        "scales": scales,
        "parameters": dict(zip(m.NAMES, plan["raw"], strict=True)),
    }
    key, sd = source["target"], scales["output"]
    losses, gaps = [], []
    for r in rows:
        q = inputs(r)
        y = replay.loop(source, q, inhibitor=True)[key]
        z = replay.loop(transformed, q, inhibitor=True)[key]
        gaps.append(float(np.max(np.abs((y - z) / sd))))
        losses.append(float(np.mean(((y[1:] - r["targets"][key][1:]) / sd) ** 2)))
    if max(gaps) > 1.0e-5:
        raise ValueError("Inexact pre-projection transport")
    result = {
        "source": source["artifact_sha256"],
        "unprojected_nmse": fmean(losses),
        "unprojected_gap_sd": max(gaps),
        "clipped": plan["projected"],
        "decay_shift": plan["decay_shift"],
        "evaluations": record["optimizer"]["evaluations"],
    }
    for name, trial in (("projected", record["initial"]), ("refined", record)):
        if "model" not in trial:
            result[name] = {"failure": trial["failure"]}
            continue
        model = trial["model"]
        solve.change.verify(model, "v4")
        p = [model["parameters"][k] for k in m.NAMES]
        expected = (
            plan["start"] if name == "projected" else record["optimizer"]["point"]
        )
        if (
            p != expected
            or model["scales"] != scales
            or model["orientation"] != signs
            or model["structure"]["contrast"] != evidence
            or (evidence["decay"] is not None and p[1] != evidence["decay"])
            or judge.assess(p) != model["optimizer"]["selection"]
            or judge.certify(p) != model["audit"]
        ):
            raise ValueError("Incompatible full-informed witness")
        result[name] = fitting(model, rows, judge.sim)
    return result


def summary(events, arms):
    """Omit a headline mean if any requested forecast failed."""
    result = {}
    for arm in arms:
        scored = [r["arms"][arm] for r in events.values() if "nmse" in r["arms"][arm]]
        scores = [v["nmse"] for v in scored]
        result[arm] = {
            "n": len(scored),
            "expected": len(events),
            "mean": fmean(scores) if len(scores) == len(events) and scores else None,
            "median_scored": median(scores) if scores else None,
            "worst_scored": max(scores, default=None),
            "dop853_gap_sd": max((x["dop853_gap_sd"] for x in scored), default=None),
        }
    return locks.plain(result)


def supported_gap(clean, diagnostic):
    """Require a material improvement over all clean fits on all three grids."""
    candidates = [
        diagnostic[k] for k in ("projected", "refined") if "nmse" in diagnostic[k]
    ]
    if not candidates:
        return None
    diffs = [
        min(
            min(v[metric] for v in clean.values()) - x[metric]
            for metric in ("nmse", "coarse_nmse", "dop853_nmse")
        )
        for x in candidates
    ]
    return max(diffs) if max(diffs) > 1.0e-5 else 0.0
