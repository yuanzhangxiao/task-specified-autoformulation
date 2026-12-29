"""Post-lock synthetic analysis, separate from invitations and discovery."""

from __future__ import annotations

from collections import Counter
from statistics import fmean, median

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import deploy

from .quality import difference


def measure(training, schedules: dict, truth: dict, responses: dict) -> dict:
    """Each target and each event counts once, including failed deployments."""
    if not schedules or set(schedules) != set(truth) or set(truth) != set(responses):
        raise ValueError("Unequal event rosters")
    brief = training.brief
    names = brief.task.names("targets")
    scale = {
        y: float(np.std(np.concatenate([r["targets"][y] for r in training.rows])))
        for y in names
    }
    if not scale or any(not np.isfinite(v) or v <= 0 for v in scale.values()):
        raise ValueError("Undefined training scale")
    result = {}
    for k, q in schedules.items():
        item = responses[k]
        forecast = item["forecast"]
        curve = forecast["curve"]
        out = curve["targets"]
        if (
            item["design"] != ids.content_hash(q)
            or curve["time"] != q["time"]
            or set(truth[k]) != set(names)
            or set(out) != set(names)
            or deploy.check(brief, q, out)
            or type(curve["fallback"]) is not bool
            or bool(forecast["issues"]) != curve["fallback"]
        ):
            raise ValueError("Invalid archived event")
        if curve["fallback"] and (
            forecast["supported"]
            or out != deploy.constant(q, brief)
            or forecast["served"] != "persistence"
        ):
            raise ValueError("Inconsistent fallback")
        if not curve["fallback"] and (
            forecast["selected"] != forecast["served"]
            or forecast["selected"] in ("none", "persistence")
        ):
            raise ValueError("Inconsistent forecast")
        scores = {}
        for y in names:
            observed = np.asarray(truth[k][y], dtype=float)
            predicted = np.asarray(out[y], dtype=float)
            if (
                observed.shape != (len(q["time"]),)
                or observed.size < 2
                or predicted.shape != observed.shape
                or not np.all(np.isfinite(observed))
                or observed[0] != q["initial"][y]
                or predicted[0] != q["initial"][y]
            ):
                raise ValueError("Changed sample support or initial data")
            value = float(np.mean(np.square((predicted[1:] - observed[1:]) / scale[y])))
            if not np.isfinite(value):
                raise ArithmeticError("Nonfinite score")
            scores[y] = value
        result[k] = {
            "targets": scores,
            "nmse": fmean(scores.values()),
            "fallback": curve["fallback"],
            "supported": forecast["supported"],
            "curve": ids.content_hash(out),
        }
    return result


def repeated(events: dict[str, dict[str, dict]], arm_names: list[str]) -> dict:
    """Average seeds first. A valid-only cell requires all of its repetitions."""
    if not arm_names or len(arm_names) != len(set(arm_names)):
        raise ValueError("Empty or repeated arm")
    trials = [events[x] for x in arm_names]
    keys = trials[0].keys()
    if not keys or any(t.keys() != keys for t in trials):
        raise ValueError("Unmatched repeated event")
    return {
        k: {
            "nmse": fmean(t[k]["nmse"] for t in trials),
            "valid": all(not t[k]["fallback"] for t in trials),
            "issued": sum(not t[k]["fallback"] for t in trials),
            "requested": len(trials),
        }
        for k in keys
    }


def effects(
    before: dict[str, dict], after: dict[str, dict], *, valid_only: bool = False
) -> dict:
    """Compare means on common events, giving each contributing system equal weight."""
    if not before or before.keys() != after.keys():
        raise ValueError("Different systems")
    systems = {}
    details = {}
    for key, left in before.items():
        right = after[key]
        if left.keys() != right.keys() or not left:
            raise ValueError("Different requests")
        matches = {
            k: _pair(prior["nmse"], right[k]["nmse"])
            for k, prior in left.items()
            if not valid_only or (prior["valid"] and right[k]["valid"])
        }
        details[key] = matches
        if matches:
            systems[key] = _pair(
                fmean(e["before"] for e in matches.values()),
                fmean(e["after"] for e in matches.values()),
            )
    rows = list(systems.values())
    events = [e for group in details.values() for e in group.values()]
    return {
        "before": fmean(e["before"] for e in rows) if rows else None,
        "after": fmean(e["after"] for e in rows) if rows else None,
        "median_before": median(e["before"] for e in rows) if rows else None,
        "median_after": median(e["after"] for e in rows) if rows else None,
        "system_counts": counts(rows),
        "event_counts": counts(events),
        "by_system": systems,
        "by_event": details,
    }


def _pair(before: float, after: float):
    tol = 1e-10 * max(1.0, before, after)
    return {
        "before": before,
        "after": after,
        "direction": int(before - after > tol) - int(after - before > tol),
        **difference(before, after),
    }


def counts(rows: list[dict]) -> dict:
    improve = Counter(x["direction"] for x in rows)
    substantial = Counter(x["material"] for x in rows)
    return {
        "n": len(rows),
        "lower": improve[1],
        "tied": improve[0],
        "higher": improve[-1],
        "better": substantial[1],
        "worse": substantial[-1],
    }
