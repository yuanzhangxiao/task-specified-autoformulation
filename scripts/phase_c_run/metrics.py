"""Score immutable rollouts. No procedure here nominates or selects a graph."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import fmean, median

from autoformalism.research import candidate_fitting, fit_feedback
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import score

from . import evidence


def identity() -> dict:
    return {
        "module": content_hash(Path(__file__).read_text()),
        "score": content_hash(Path(score.__file__).read_text()),
    }


def summarize(stats: list[dict]) -> dict:
    """Keep missing and constant-output errors in the denominator."""
    values = [row["nmse"] for row in stats]
    usable = bool(stats) and all(x is not None for x in values)
    return {
        "events": len(stats),
        "failed": sum(x["status"] == "failed" for x in stats),
        "scored": sum(x is not None for x in values),
        "mean": fmean(values) if usable else None,
        "median": median(values) if usable else None,
        "worst": max(values) if usable else None,
    }


def _features(rows: list[dict], curves: list[dict], scales: dict) -> dict:
    """Repeated misses of this one realization, without a convergence claim."""
    if any(s <= 0 for s in scales.values()):
        return {"status": "constant_output", "repeated": [], "pairs": []}
    views = [
        {
            "trajectory_id": r["trajectory_id"],
            "time": r["time"],
            "observed": r["targets"],
            "predicted": y,
        }
        for r, y in zip(rows, curves, strict=True)
    ]
    points, events = fit_feedback.landmarks(views, scales)
    persistent = candidate_fitting._persistent([{"points": points}])
    pairs = [v for v in events if v["observed_pair"]]
    return {
        "status": "single_fit_review",
        "repeated": persistent,
        "pairs": pairs,
        "retained": sum(q["reversal_retained"] for q in pairs),
    }


def review(rows: list[dict], attempts: list[dict], logical: dict, model: dict) -> dict:
    """All-or-nothing arm means. Per-target and per-event errors remain available."""
    scales = score._scales(rows)
    scores = [
        score.error(row, a, scales) | {"event": row["trajectory_id"]}
        for row, a in zip(rows, attempts, strict=True)
    ]
    result = {"scores": scores, **summarize(scores)}
    if result["failed"]:
        return result
    curves = [v["predicted"] for v in attempts]
    return result | {
        "per_target": {
            y: fmean(z["per_target"][y] for z in scores)
            if all(z["per_target"][y] is not None for z in scores)
            else None
            for y in scales
        },
        "minimum": {y: min(min(a[y]) for a in curves) for y in scales},
        "features": _features(rows, curves, scales),
        "contrasts": evidence.isolated(logical, model, rows, curves),
    }


def compare(
    rows: list[dict], issued: dict, recommendation: dict, logical: dict
) -> dict:
    """Verify every request was stripped of all post-start observations."""
    if (
        issued["decision"] != recommendation["artifact_sha256"]
        or logical["public"] != recommendation["public"]
        or recommendation["events"] != [r["trajectory_id"] for r in rows]
    ):
        raise ValueError("Different fitting events")
    order = recommendation["order"]
    attempts = issued["records"]
    for row, rec in zip(rows, attempts, strict=True):
        good = [k for k in order if rec["attempts"][k]["status"] == "forecast"]
        if (
            rec["design"] != content_hash(inputs(row))
            or not good
            or rec["method"] != good[0]
            or rec["model"] != recommendation["models"][good[0]]
        ):
            raise ValueError("Changed training design or numerical order")
    alternatives = {
        name: review(
            rows,
            [v["attempts"][name] for v in attempts],
            logical,
            {"artifact_sha256": model},
        )
        for name, model in recommendation["models"].items()
    }
    usage = Counter(v["method"] for v in attempts)
    used = usage.keys()
    chosen = order[0]
    result = alternatives[chosen]
    if set(used) != {chosen}:
        # Mixed curves are useful numerical diagnostics but constitute no single ODE.
        curves = [v["attempts"][v["method"]] for v in attempts]
        metrics = review(rows, curves, logical, {"artifact_sha256": None})
        result = {
            k: v for k, v in metrics.items() if k not in ("features", "contrasts")
        }
    return {
        "selected": chosen,
        "usage": dict(usage),
        "fallbacks": len(rows) - usage[chosen],
        "reported": result,
        "alternatives": alternatives,
        "reference": recommendation["choices"]["initial"]["route"],
        "mechanisms": recommendation["reviews"][chosen],
    }


def gain(before: dict, after: dict) -> dict:
    """Revisit the same places as in the preceding model's warnings."""
    original = before["features"]["repeated"]
    shared = {
        (p["trajectory_id"], p["target"], p["kind"], p["index"])
        for p in after["features"]["repeated"]
    }
    return {
        "before": len(original),
        "after": len(after["features"]["repeated"]),
        "remaining": sum(
            (p["trajectory_id"], p["target"], p["kind"], p["index"]) in shared
            for p in original
        ),
    }


def suite(packets: dict[str, dict]) -> dict:
    """Use equal event weights within the suite. Also show equal task weights."""
    if not packets:
        raise ValueError("Empty cohort")
    data = [q["reported"] for q in packets.values()]
    events = [z for q in data for z in q["scores"]]
    all_scored = all(q["mean"] is not None for q in data)
    return {
        "tasks": len(packets),
        "event_statistics": summarize(events),
        "task_average": fmean(x["mean"] for x in data) if all_scored else None,
        "task_median": median(x["mean"] for x in data) if all_scored else None,
        "preference": dict(Counter(m["selected"] for m in packets.values())),
        "issued": dict(sum((Counter(m["usage"]) for m in packets.values()), Counter())),
        "fallbacks": sum(m["fallbacks"] for m in packets.values()),
        "initial_disposition": dict(Counter(m["reference"] for m in packets.values())),
        "scope": {
            k: dict(Counter(m["mechanisms"][k] for m in packets.values()))
            for k in ("paths", "necessary_conditions", "reading", "probability")
        },
        "training_only": True,
    }
