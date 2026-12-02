"""Refine a shared split-meal timing witness and verify it on a finer grid."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import check_t2_split_peak_capacity as grid

NAMES = ("i_offset", "i_egp", "i_meal", "i_glucose")
SCALES = np.array([0.05, 0.1, 0.05, 0.04])


def event_metrics(row: dict, insulin: np.ndarray) -> dict:
    """Compare actual extrema and report first-window and recovery diagnostics."""
    t, obs = np.asarray(row["time"]), np.asarray(row["targets"]["I"])
    meal = row["inputs"][grid.study.engine.base.ode.MEAL]
    onset = grid.conditional.trial.engine.prior.scores.first_meal_window(t, meal)[
        "onset"
    ]
    obs_t, pred_t = (grid.conditional.shapes.peaks(t, y, onset) for y in (obs, insulin))
    obs_h = np.interp(obs_t, t, obs)
    pred_h = np.interp(pred_t, t, insulin)
    if len(obs_t) != 2:
        raise ValueError("Require a pair of observed insulin peaks")
    near = (np.inf, np.inf)
    # Match a peak list even when it has extras, for a graded search direction.
    for a, b in product(
        combinations(range(len(obs_t)), min(2, len(pred_t))),
        combinations(range(len(pred_t)), min(2, len(pred_t))),
    ):
        if not a:
            break
        dt = np.abs(np.asarray(pred_t)[list(b)] - np.asarray(obs_t)[list(a)])
        dh = np.abs(pred_h[list(b)] - obs_h[list(a)])
        key = (float(dt.max()), float(dh.max()))
        near = min(near, key)
    timing_err, height_err = near
    tol = max(5.0, 0.10 * (obs.max() - np.interp(onset, t, obs)))
    features = grid.conditional.trial.scores.measure(
        row, row["targets"] | {"I": insulin}, dict.fromkeys(row["targets"], 1.0)
    )
    return {
        "observed": obs_t,
        "forecast": pred_t,
        "observed_heights": obs_h.tolist(),
        "forecast_heights": pred_h.tolist(),
        "height_tolerance": float(tol),
        "timing": len(pred_t) == 2 and timing_err <= 10,
        "both_heights": bool(
            len(pred_t) == 2 and timing_err <= 10 and height_err <= tol
        ),
        "max_time_error": timing_err if pred_t else None,
        "max_height_error": height_err if pred_t else None,
        "rmse": float(np.sqrt(np.mean((obs - insulin) ** 2))),
        "endpoint_error": features["end_level_error"],
        "late_change_error": features["late_change_error"],
        "first_window_rise": features["first_meal"]["predicted_rise"],
        "observed_first_rise": features["first_meal"]["observed_rise"],
        "first_profile_pass": features["first_profile"]["all_passed"],
        "lag": features["paired_peaks"]["forecast"]["lag_min"],
        "observed_lag": features["paired_peaks"]["observed"]["lag_min"],
    }


def rank(events: dict):
    """Prioritize peak number, time and height, then mean scaled curve RMSE."""
    items = list(events.values())
    return (
        sum(abs(2 - len(m["forecast"])) for m in items),
        max(
            max(
                0.0,
                (m["max_time_error"] if m["max_time_error"] is not None else 300.0)
                - 10,
            )
            for m in items
        ),
        max(
            max(
                0.0,
                (m["max_height_error"] if m["max_height_error"] is not None else 1e6)
                / m["height_tolerance"]
                - 0.995,
            )
            for m in items
        ),
        float(np.mean([m["rmse"] / m["height_tolerance"] for m in items])),
    )


def optimize(ep, rows, gains_min):
    """Compare fixed bounded coefficient perturbations with a shared step schedule."""
    spec = grid.study.engine.base.parameter_spec("secretion")
    bounds = np.array([spec[k][1:] for k in NAMES])
    bounds[-1, 0] = gains_min
    ref = ep["reference"]
    f = grid.study.engine.base._forcing(ref, rows, ref["substeps"])
    t = np.asarray(rows[0]["time"])
    dense = np.linspace(t[0], t[-1], f.meal.shape[1])
    gp = np.array([np.interp(dense, t, r["targets"]["Gp"]) for r in rows])
    p = ep["parameters"]
    visited = {}

    def score(x):
        x = np.clip(x, *bounds.T)
        key = tuple(np.round(x, 10))
        if key not in visited:
            trial = ep | {"parameters": p | dict(zip(NAMES, key, strict=True))}
            y = grid.conditional.conditional_insulin(trial, f, gp)[:, :: f.substeps]
            ev = {
                r["trajectory_id"]: event_metrics(r, yi)
                for r, yi in zip(rows, y, strict=True)
            }
            visited[key] = rank(ev)
        return visited[key], np.asarray(key)

    x = np.array([p[k] for k in NAMES], dtype=float)
    x[3] = max(gains_min, x[3])
    # Scan a shared offset first. Both meals have the same concentration units.
    best, x = min(
        (score(x + np.array([step, 0, 0, 0])) for step in np.linspace(-0.08, 0.08, 33)),
        key=lambda trial: trial[0],
    )
    directions = [
        z for z in product((-1, 0, 1), repeat=4) if 0 < np.count_nonzero(z) <= 2
    ]
    for scale in (4, 2, 1, 0.5, 0.25, 0.125, 0.0625):
        for _ in range(10):
            value, point = min(
                (score(x + scale * SCALES * delta) for delta in directions),
                key=lambda trial: trial[0],
            )
            if value >= best:
                break
            best, x = value, point
    return {
        "parameters": p | dict(zip(NAMES, x.tolist(), strict=True)),
        "calls": len(visited),
    }


def audit(ep, rows, n):
    ref = ep["reference"]
    f = grid.study.engine.base._forcing(ref, rows, n)
    t = np.asarray(rows[0]["time"])
    dense = np.linspace(t[0], t[-1], f.meal.shape[1])
    gp = np.array([np.interp(dense, t, r["targets"]["Gp"]) for r in rows])
    y = grid.conditional.conditional_insulin(ep, f, gp)[:, :: f.substeps]
    results = {
        r["trajectory_id"]: event_metrics(r, v) for r, v in zip(rows, y, strict=True)
    }
    return results, {
        r["trajectory_id"]: {
            "time": t.tolist(),
            "observed": r["targets"]["I"],
            "predicted": v.tolist(),
        }
        for r, v in zip(rows, y, strict=True)
    }


def run(root: Path, source: Path = grid.study.DEFAULT):
    origin = sealed_read(source / "fits/fold0/secretion_routed.json")
    capacity = sealed_read(root / "capacity.json")
    cohort = grid.study.primary.prior.base.load_rows()
    rows = [cohort[k] for k in grid.EVENTS]
    if (
        capacity["source"] != origin["artifact_sha256"]
        or capacity["rows"] != content_sha256(rows)
        or capacity["events"] != list(grid.EVENTS)
        or not set(grid.EVENTS) <= set(origin["value"]["fit_ids"])
    ):
        raise ValueError("Input schedules or parent changed")
    identity = {
        "capacity": capacity["artifact_sha256"],
        "code": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    ep = origin["value"] | {"parameters": capacity["best"]["parameters"]}
    result = {}
    for label, minimum in (("free", 0.0), ("positive", 0.05)):
        fit = grid.study.primary.prior.cached(
            root / "capacity-profiles" / identity["code"][:12] / f"refine-{label}.json",
            identity | {"min_glucose_gain": minimum},
            lambda minimum=minimum: optimize(ep, rows, minimum),
        )["value"]
        candidate = ep | {"parameters": fit["parameters"]}
        grid.study.engine.prior.prior._parameters(candidate)
        native, curves = audit(candidate, rows, ep["reference"]["substeps"])
        fine, _ = audit(candidate, rows, 4 * ep["reference"]["substeps"])
        result[label] = fit | {"native": native, "fine": fine, "curves": curves}
    best = min(result.values(), key=lambda r: rank(r["native"]))
    return sealed_write(
        root / "capacity-refined.json",
        identity
        | {
            "best": best,
            "arms": result,
            "event_ids": list(grid.EVENTS),
            "used_for_selection": False,
            "other_events_scored": False,
            "post_grid": True,
            "fixed_timescales": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=grid.DEFAULT)
    parser.add_argument("--source", type=Path, default=grid.study.DEFAULT)
    args = parser.parse_args()
    result = run(args.root, args.source)
    print(result["artifact_sha256"], result["best"]["native"])
