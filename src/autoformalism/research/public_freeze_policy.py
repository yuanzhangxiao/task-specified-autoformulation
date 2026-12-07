"""Prospective decisions and observational checks for public continuous-time models."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from autoformalism.research.trajectory_shape_revision import measure_shape


def fitting_scales(rows: list[dict], targets: list[str]) -> dict:
    """Fix one positive normalization for each target using fitting events only."""
    if not rows or any(not r["id"].startswith("train_") for r in rows):
        raise ValueError("Training rows required for normalization")
    scales = {
        t: float(np.std(np.concatenate([r["targets"][t] for r in rows])))
        for t in targets
    }
    if any(not np.isfinite(v) or v <= 0 for v in scales.values()):
        raise ValueError("A fitting target has no finite positive scale")
    return scales


def _ancestors(node: str, edges: dict) -> tuple[set, set]:
    pending, states, inputs = [node], set(), set()
    while pending:
        here = pending.pop()
        if here in states:
            continue
        states.add(here)
        for source in edges[here]:
            if source in edges:
                pending.append(source)
            else:
                inputs.add(source)
    return states, inputs


def equality_screen(
    description: dict, rows: list[dict], scales: dict, tolerance_fraction: float
) -> dict:
    """Check equal deterministic histories before fitting on comparable grid prefixes.

    Known measured initial values, all supplied upstream histories, common hidden
    initialization and uniqueness imply equal forecasts until a history diverges.
    A witness excludes simultaneous pointwise agreement within the stated tolerance.
    """
    if any(not r["id"].startswith("train_") for r in rows):
        raise ValueError("Only training data may enter the pre-fit screen")
    edges = description["rhs_sources"]
    initials = description["initial_dependencies"]
    checked, witnesses = {}, []
    for target, scale in scales.items():
        if description["target_kinds"][target] not in ("ode", "differential"):
            checked[target] = "unsupported target kind"
            continue
        states, drivers = _ancestors(target, edges)
        initial_sources = {s for s in states if s in scales}
        for state in states:
            initial_sources.update(initials.get(state, []))
        if not initial_sources <= (set(scales) | rows[0]["supplied"].keys()):
            checked[target] = "unresolved initializer"
            continue
        checked[target] = 0
        for a, b in combinations(rows, 2):

            def initial(r, source):
                return (r["targets"] if source in scales else r["supplied"])[source][0]

            if any(initial(a, s) != initial(b, s) for s in initial_sources):
                continue
            n = min(len(a["time"]), len(b["time"]))
            same = np.equal(a["time"][:n], b["time"][:n])
            for driver in drivers:
                same &= np.equal(a["supplied"][driver][:n], b["supplied"][driver][:n])
            end = int(np.flatnonzero(~same)[0]) if not same.all() else n
            if not end:
                continue
            checked[target] += 1
            dy = np.abs(
                np.subtract(a["targets"][target][:end], b["targets"][target][:end])
            )
            i = int(np.argmax(dy))
            if dy[i] > 2 * tolerance_fraction * scale:
                witnesses.append(
                    {
                        "target": target,
                        "events": [a["id"], b["id"]],
                        "time": float(a["time"][i]),
                        "observed_difference": float(dy[i]),
                        "minimum_one_event_error": float(dy[i] / 2),
                        "pointwise_tolerance": tolerance_fraction * scale,
                        "common_initial_sources": sorted(initial_sources),
                        "common_input_histories": sorted(drivers),
                    }
                )
    return {
        "checked_pairs": checked,
        "witnesses": witnesses,
        "excluded": bool(witnesses),
    }


def score_panel(
    curves: dict, rows: list[dict], scales: dict, domains: dict, domain_tol: float
) -> dict:
    """Score every target and event, keeping incomplete forecasts in the denominator."""
    events, failures, counts = {}, [], []
    by_target: dict[str, list] = {k: [] for k in scales}
    for row in rows:
        key = row["id"]
        event, predicted = {}, curves.get(key, {})
        for target, scale in scales.items():
            values = np.asarray(predicted.get(target, []), dtype=float)
            if values.shape != (len(row["time"]),) or not np.isfinite(values).all():
                failures.append([key, target, "incomplete or nonfinite forecast"])
                continue
            minimum = float(np.min(values))
            domain = domains.get(target, "unspecified")
            if (domain == "nonnegative" and minimum < -domain_tol) or (
                domain == "positive" and minimum <= 0
            ):
                failures.append([key, target, "sampled domain violation", minimum])
            shape = measure_shape(row["time"], row["targets"][target], values, scale)
            event[target] = {"nmse": shape["nmse"], "features": shape["features"]}
            counts.extend(v for v in shape["features"].values() if v is not None)
            by_target[target].append(shape["nmse"])
        events[key] = {
            "targets": event,
            "mean": float(np.mean([v["nmse"] for v in event.values()]))
            if set(event) == set(scales)
            else None,
        }
    means = {
        k: float(np.mean(v)) if len(v) == len(rows) and v else None
        for k, v in by_target.items()
    }
    return {
        "events": events,
        "mean": float(np.mean(list(means.values())))
        if all(v is not None for v in means.values())
        else None,
        "by_target": means,
        "hard_issues": failures,
        "shape_failures": len(counts) - sum(counts),
        "shape_checks": len(counts),
    }


def decide_primary(
    scores: dict, descriptions: dict, eligible: list, limit: float, margin: float
) -> str | None:
    """Minimize complexity within a predeclared absolute loss tolerance of the best."""
    pool = [
        k
        for k in eligible
        if not scores[k]["hard_issues"]
        and scores[k]["mean"] is not None
        and scores[k]["mean"] <= limit
    ]
    if not pool:
        return None
    best = min(scores[k]["mean"] for k in pool)
    tied = [k for k in pool if scores[k]["mean"] <= best + margin]
    return min(
        tied,
        key=lambda k: (
            len(descriptions[k]["latent_states"]),
            descriptions[k]["parameter_count"],
            scores[k]["shape_failures"],
            scores[k]["mean"],
            k,
        ),
    )
