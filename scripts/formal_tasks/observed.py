"""Post-selection diagnostics using only training inputs and training outcomes."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

import numpy as np

from autoformalism.research import fit_contrasts, fit_feedback
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import results
from scripts.feature_revision import features
from scripts.protected_rehearsal import audit, predict, shapes, tally


def stats(rows: list[dict], curves: list[dict], scales: dict) -> dict:
    """Score all forecasts, including numerical fallbacks."""
    targets = sorted(scales)
    drivers = sorted(rows[0]["inputs"])
    meta = {"targets": targets, "external_inputs": drivers, "required_inputs": drivers}
    tests, events = [], []
    for i, (r, pred) in enumerate(zip(rows, curves, strict=True)):
        if set(r["targets"]) != set(pred) or sorted(pred) != targets:
            raise ValueError("Unmatched forecast columns")
        events.append(
            {
                "trajectory_id": r["trajectory_id"],
                "time": r["time"],
                "observed": r["targets"],
                "predicted": pred,
            }
        )
        for j, name in enumerate(targets):
            record = shapes.trace(
                r["time"], r["targets"][name], pred[name], scales[name]
            )
            tests.append({"row": i, "output": j, "tests": record})
    contrasts = fit_contrasts.assess(meta, rows, events, scales)
    shapes.order_targets(contrasts, targets, scales)
    _, labels = fit_feedback.landmarks(events, scales)
    return audit._score(rows, curves, scales) | {
        "contrasts": contrasts,
        "shapes": tests,
        "landmarks": labels,
    }


def joint_counts(reports: list[dict]) -> dict:
    """Distinguish single tests from complete features and keep denominators."""
    checks, groups = {}, {}
    for dest, count in [(checks, shapes.counts), (groups, features.summarize)]:
        for report in reports:
            for name, (ok, n) in count(report).items():
                a, b = dest.get(name, (0, 0))
                dest[name] = [a + ok, b + n]
    pairs = [q for r in reports for q in r["contrasts"]["pairs"]]
    rare = [p for p in pairs if p["mandatory"]]
    doubles = [p for r in reports for p in r["landmarks"] if p["observed_pair"]]
    scores = [r["nmse"] for r in reports]
    events = [fmean(d.values()) for r in reports for d in r["events"].values()]
    return {
        "models": len(scores),
        "mean": fmean(scores),
        "median": float(np.median(scores)),
        "worst": max(scores),
        "events": len(events),
        "event_mean": fmean(events),
        "worst_event": max(events),
        "checks": checks,
        "features": groups,
        "individual": [sum(q[i] for q in checks.values()) for i in (0, 1)],
        "complete": [sum(q[i] for q in groups.values()) for i in (0, 1)],
        "contrasts": [sum(p["adequate"] for p in pairs), len(pairs)],
        "informative": sum(p["informative"] for p in pairs),
        "auxiliaries_changed": sum(bool(p["changed_auxiliaries"]) for p in pairs),
        "rare": [sum(p["adequate"] for p in rare), len(rare)],
        "rare_outputs": tally.rare_targets(reports),
        "reversals": [sum(bool(p["reversal_retained"]) for p in doubles), len(doubles)],
    }


def compare(a: dict, b: dict) -> dict:
    """Check every feature and event. Do not cancel gains against losses."""
    old, new = features._passed(a), features._passed(b)
    changes = [
        {"gained": len(right - left), "lost": len(left - right)}
        for left, right in zip(old, new, strict=True)
    ]
    if set(a["events"]) != set(b["events"]):
        raise ValueError("Different events")
    events = [
        results.compare(fmean(v.values()), fmean(b["events"][i].values()))
        for i, v in a["events"].items()
    ]
    return results.compare(a["nmse"], b["nmse"]) | {
        "features": changes[0],
        "checks": changes[1],
        "events": dict(Counter(r["practical"] for r in events)),
    }


def _frozen_difference(left: dict, right: dict, name: str, start: int, j: int) -> dict:
    """Preserve the pair orientation even for a negative response."""
    delta = np.subtract(right[name], left[name])
    return {
        "at_extreme": float(delta[j]),
        "rms": float(np.mean(delta[start:] ** 2) ** 0.5),
        "max_abs": float(np.max(np.abs(delta[start:]))),
    }


def probes(rows: list[dict], curves: list[dict], report: dict, model: tuple) -> list:
    """Change just one driver in both auxiliary contexts for each strongest pair.

    Choose by measured RMS and break ties in the existing pair order.
    These crossed schedules are model
    probes. They have no observed outcomes and cannot affect model selection.
    """
    requests = {r["trajectory_id"]: inputs(r) for r in rows}
    predicted = {r["trajectory_id"]: p for r, p in zip(rows, curves, strict=True)}
    selected = {}
    for pair in report["contrasts"]["pairs"]:
        key = (pair["driver"], pair["target"])
        if key not in selected or pair["rms"] > selected[key]["rms"]:
            selected[key] = pair
    cache = {}

    def swap(a: str, b: str, driver: str) -> dict | None:
        x, y = requests[a], requests[b]
        if any(x[k] != y[k] for k in ("initial", "time", "covariates")) or any(
            v != y["inputs"][k] for k, v in x["inputs"].items() if k != driver
        ):
            raise ValueError("Noncomparable intervention pair")
        # If no other histories change, this is an observed schedule already.
        if x["auxiliaries"] == y["auxiliaries"]:
            return predicted[b]
        q = x | {"inputs": x["inputs"] | {driver: y["inputs"][driver]}}
        digest = content_hash(q)
        if digest not in cache:
            trial = predict.one(*model, q)
            if trial["design"] != digest:
                raise ValueError("Wrong crossed schedule")
            cache[digest] = None if trial["fallback"] else trial["predicted"]
        return cache[digest]

    table = []
    for (driver, name), p in sorted(selected.items()):
        a, b = p["off"], p["on"]
        j = requests[a]["time"].index(p["peak_time"])
        ab = swap(a, b, driver)
        ba = swap(b, a, driver)
        info = {"pair": p, "with_off_aux": None, "with_on_aux": None}
        if ab is not None:
            info["with_off_aux"] = _frozen_difference(
                predicted[a], ab, name, p["start"], j
            )
        if ba is not None:
            info["with_on_aux"] = _frozen_difference(
                ba, predicted[b], name, p["start"], j
            )
        table.append(info)
    return table
