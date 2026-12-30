"""Independent post-lock scoring of a complete panel. No method is selected here."""

from __future__ import annotations

from collections import Counter
from math import fsum, isfinite
from statistics import mean, median

import numpy as np

from . import registry

CONTRASTS = {"A": (("0", "2"), ("1", "3")), "B": (("0", "1"), ("2", "3"))}
COMPARISONS = (
    ("successor", "frozen"),
    ("successor", "library"),
    ("library", "frozen"),
    ("frozen", "algorithm"),
    ("successor", "algorithm"),
    ("algorithm_library", "algorithm"),
    ("library", "algorithm_library"),
    ("successor", "algorithm_library"),
)


def variance(rows: list[dict]) -> dict[str, float]:
    """Pool measured samples across training events, including initial conditions."""
    if not rows:
        raise ValueError("No training rows")
    names = sorted(rows[0]["targets"])
    if not names or any(set(r["targets"]) != set(names) for r in rows):
        raise ValueError("Different targets")
    var = {}
    for name in names:
        y = [v for r in rows for v in r["targets"][name]]
        center = fsum(y) / len(y)
        var[name] = fsum((x - center) ** 2 for x in y) / len(y)
        if min(y) == max(y) or not isfinite(var[name]) or var[name] <= 0:
            raise ValueError("Invalid or constant training response")
    return var


def loss(error: list[float], scale: float) -> float:
    if not error or scale <= 0 or not all(map(isfinite, error)):
        raise ValueError("Invalid residual or variance")
    result = fsum(x * x for x in error) / len(error) / scale
    if not isfinite(result):
        raise ValueError("Non-finite NMSE")
    return result


def _target_errors(y: dict, fitted: dict, scales: dict) -> dict:
    if set(y) != set(fitted) or set(y) != set(scales):
        raise ValueError("Target mismatch")
    result = {}
    for name in scales:
        if len(y[name]) < 2 or fitted[name][0] != y[name][0]:
            raise ValueError("Lost start")
        result[name] = [
            a - b for a, b in zip(fitted[name][1:], y[name][1:], strict=True)
        ]
    return result


def score(scales: dict, truth: dict, forecasts: dict) -> dict:
    """One schedule counts once. Paired effects use the same absolute training scale."""
    slots = sorted({s for pairs in CONTRASTS.values() for pair in pairs for s in pair})
    if (
        sorted(truth) != slots
        or sorted(forecasts) != slots
        or any(r["time"] != truth[slots[0]]["time"] for r in truth.values())
    ):
        raise ValueError("Need one complete common-grid factorial panel")
    residuals = {}
    events = {}
    for s in slots:
        x = forecasts[s]
        curve = x["curve"]
        if curve["time"] != truth[s]["time"]:
            raise ValueError("Changed event times")
        r = _target_errors(truth[s]["targets"], curve["targets"], scales)
        if any(len(v) != len(curve["time"]) - 1 for v in r.values()):
            raise ValueError("Changed target lengths")
        residuals[s] = r
        by_target = {key: loss(v, scales[key]) for key, v in r.items()}
        events[s] = {
            "targets": by_target,
            "nmse": mean(by_target.values()),
            "fallback": curve["fallback"],
            "supported": x["supported"],
        }
    effects = {}
    for name, pairs in CONTRASTS.items():
        pair_losses = {}
        for first, second in pairs:
            pair_losses[first + "-" + second] = {
                key: loss(
                    [
                        b - a
                        for a, b in zip(
                            residuals[first][key], residuals[second][key], strict=True
                        )
                    ],
                    scales[key],
                )
                for key in scales
            }
        effects[name] = {
            "pairs": pair_losses,
            "nmse": mean(mean(x.values()) for x in pair_losses.values()),
        }
    return {
        "events": events,
        "nmse": mean(e["nmse"] for e in events.values()),
        "effects": effects,
    }


def comparison(first: float, second: float) -> dict:
    change = first - second
    tolerance = 1e-10 * max(1, abs(first), abs(second))
    threshold = max(1e-4, 0.05 * second)
    return {
        "delta": change,
        "outcome": "win"
        if change < -tolerance
        else "loss"
        if change > tolerance
        else "tie",
        "material": "gain"
        if change < -threshold
        else "harm"
        if change > threshold
        else "small",
    }


def family_summary(changes: dict[str, float], families: dict[str, str]) -> dict:
    """Bootstrap intact families. The estimand weights individual systems equally."""
    if set(changes) != set(families) or len(set(families.values())) < 2:
        raise ValueError("Missing systems or families")
    keys = sorted(set(families.values()))
    groups = [[changes[k] for k in sorted(changes) if families[k] == g] for g in keys]
    draws = np.random.default_rng(30122026).integers(
        len(groups), size=(20000, len(groups))
    )
    means = np.array(list(map(fsum, groups)))[draws].sum(axis=1) / np.array(
        list(map(len, groups))
    )[draws].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975], method="linear")
    out = {g: mean(v for c, v in changes.items() if families[c] != g) for g in keys}
    return {
        "interval": [float(low), float(high)],
        "leave_out": out,
        "leave_range": [min(out.values()), max(out.values())],
        "negative_omissions": sum(v < 0 for v in out.values()),
    }


def variants(label: str) -> tuple[str, ...]:
    if label in ("algorithm", "algorithm_library"):
        return (label,)
    if label not in {"library", "successor", "frozen"}:
        raise ValueError("Unknown policy")
    return tuple(f"{label}.s{i}" for i in registry.REPS)


def figures(
    rows: dict, label: str, measure: str = "nmse", rep: int | None = None
) -> dict:
    """Compute means of errors, never means of trajectories."""
    keys = variants(label)
    if rep is not None and len(keys) > 1:
        keys = (keys[rep],)
    return {
        case: mean(
            r[a]["nmse"] if measure == "nmse" else r[a]["effects"][measure]["nmse"]
            for a in keys
        )
        for case, r in rows.items()
    }


def compare(
    rows: dict, families: dict, left: str, right: str, metric: str = "nmse"
) -> dict:
    x, y = figures(rows, left, metric), figures(rows, right, metric)
    pairs = {key: comparison(x[key], y[key]) for key in x}
    diffs = {k: r["delta"] for k, r in pairs.items()}
    reps = []
    for i in registry.REPS:
        a, b = figures(rows, left, metric, i), figures(rows, right, metric, i)
        reps.append(mean(a[k] - b[k] for k in a))
    return {
        **comparison(mean(x.values()), mean(y.values())),
        "median_delta": median(diffs.values()),
        "cases": pairs,
        "repetition_deltas": reps,
        "counts": dict(Counter(r["outcome"] for r in pairs.values())),
        "thresholds": dict(Counter(r["material"] for r in pairs.values())),
        "families": family_summary(diffs, families),
    }


def summarize(rows: dict, families: dict) -> dict:
    """Numerical contrasts only. A promotion also requires the registered safeguards."""
    if set(rows) != set(families) or any(
        set(row) != set(registry.ARMS) for row in rows.values()
    ):
        raise ValueError("Incomplete methods")
    methods = {}
    for name in sorted({s for pair in COMPARISONS for s in pair}):
        base = figures(rows, name)
        events = [
            e
            for row in rows.values()
            for arm in variants(name)
            for e in row[arm]["events"].values()
        ]
        methods[name] = {
            "mean": mean(base.values()),
            "median": median(base.values()),
            "worst": max(base.values()),
            "max_case": max(base, key=base.get),
            "scheduled": len(events),
            "supported": sum(e["supported"] for e in events),
            "fallbacks": sum(e["fallback"] for e in events),
            "effects": {k: mean(figures(rows, name, k).values()) for k in CONTRASTS},
            "runs": [
                mean(figures(rows, name, rep=i).values())
                for i in range(len(variants(name)))
            ],
        }
    pairs = {}
    for a, b in COMPARISONS:
        pairs[a + "-" + b] = {
            metric: compare(rows, families, a, b, metric)
            for metric in ("nmse", *CONTRASTS)
        }
    return {"policies": methods, "comparisons": pairs}
