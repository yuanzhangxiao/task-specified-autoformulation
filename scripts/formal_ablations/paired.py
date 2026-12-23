"""Paired effects at the registered granularity. Positive deltas increase error."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean, median

from scripts.feature_revision import features

from . import design

RULE = design.controls()["material_nmse_difference"]
ARMS = {
    "parent": "Constructed parent",
    "coefficients": "First 8 refits",
    "refit": "Fixed structure",
    "equations": "Equation expansion",
    "no_route": "Stop before graph edits",
    "frozen": "Frozen method",
    "unprotected": "Without feature protection",
    "extra": "One additional pass",
    "first_20b": "20B only in round 1",
    "first_combined": "Combined in round 1",
    "last_20b": "20B only in round 2",
    "last_combined": "Combined in round 2",
}
# Each entry is (reference, treatment, policy defining the common opportunity).
CONTRASTS = [
    ("parent", "frozen", "parent"),
    ("parent", "coefficients", "coefficients"),
    ("coefficients", "equations", "equations"),
    ("equations", "no_route", "focused"),
    ("equations", "frozen", "focused"),
    ("no_route", "frozen", "no_route"),
    ("parent", "refit", "refit"),
    ("refit", "frozen", "refit"),
    # Descriptive effort comparison, separate from the registered slot ceiling.
    ("refit", "equations", "refit"),
    ("unprotected", "frozen", "unprotected"),
    ("frozen", "extra", "extra"),
]
for _stage in ("first", "last"):
    _lm, _union = f"{_stage}_20b", f"{_stage}_combined"
    CONTRASTS.extend(
        [("frozen", _lm, _lm), ("frozen", _union, _union), (_lm, _union, _lm)]
    )


def classify(left: float, right: float, *, material: bool = True) -> str:
    """Labels always describe the right-hand policy relative to the left-hand one."""
    threshold = (
        max(RULE["absolute"], RULE["relative_to_smaller"] * min(left, right))
        if material
        else 0.0
    )
    if abs(right - left) <= threshold:
        return "tied"
    return "lower" if right < left else "higher"


def milestones(report: dict) -> dict:
    """Stable keys include the observation identity, never the model's prediction."""
    data = report["diagnostics"]
    if data is None:
        raise ValueError("No feature comparison for unscored events")
    events = [e["event"] for e in report["events"]]
    targets = data["targets"]
    out = {
        "feature": {
            (events[i], targets[j], key): not missed
            for i, j, key, missed in features._groups(data)
        },
        "individual": {
            (events[row["row"]], targets[row["output"]], key): x["ok"]
            for row in data["shapes"]
            for key, x in row["tests"].items()
        },
        "order": {
            (q["trajectory_id"], q["target"]): q["reversal_retained"]
            for q in data["landmarks"]
            if q["observed_pair"]
        },
        "contrast": {},
        "isolated": {},
        "rare": {},
    }
    for q in data["contrasts"]["pairs"]:
        key = tuple(q[k] for k in ("driver", "target", "off", "on"))
        if key in out["contrast"]:
            raise ValueError("Duplicate intervention pair")
        out["contrast"][key] = q["adequate"]
        if not q["changed_auxiliaries"]:
            out["isolated"][key] = q["adequate"]
        if q["mandatory"]:
            out["rare"][key] = q["adequate"]
    return out


def transitions(before: dict, after: dict) -> dict:
    """Count regressions even when they are numerically offset by gains."""
    if before.keys() != after.keys():
        raise ValueError("Different measured features or responses")
    left = {k for k, v in before.items() if v}
    right = {k for k, v in after.items() if v}
    return {
        "from": len(left),
        "to": len(right),
        "total": len(before),
        "gained": len(right - left),
        "lost": len(left - right),
    }


def compare_task(left: dict, right: dict) -> dict:
    if (
        left["panel"] != right["panel"]
        or left["scales"] != right["scales"]
        or [q["event"] for q in left["events"]] != [q["event"] for q in right["events"]]
    ):
        raise ValueError("Changed task, training scales or events")
    a = left["summary"]["mean"]
    b = right["summary"]["mean"]
    checks = (milestones(left), milestones(right))
    changes = {k: transitions(v, checks[1][k]) for k, v in checks[0].items()}
    before = [r["nmse"] for r in left["events"]]
    after = [r["nmse"] for r in right["events"]]
    return {
        "panel": left["panel"],
        "left": a,
        "right": b,
        "delta": b - a,
        "material": classify(a, b),
        "raw": classify(a, b, material=False),
        "events": len(before),
        "worst_left": max(before),
        "worst_right": max(after),
        "event_counts": counts(before, after),
        "changes": changes,
    }


def counts(before: list, after: list, *, material: bool = True) -> dict:
    out = {"lower": 0, "tied": 0, "higher": 0}
    for a, b in zip(before, after, strict=True):
        out[classify(a, b, material=material)] += 1
    return out


def _sum(records: list[dict]) -> dict:
    return {key: sum(d[key] for d in records) for key in records[0]}


def describe(rows: dict) -> dict:
    """Use both the published weighting and one vote per numerical training panel."""
    if not rows:
        return {"variants": 0, "panels": 0}
    keys = sorted(rows)
    left = [rows[k]["left"] for k in keys]
    right = [rows[k]["right"] for k in keys]
    mean_left, mean_right = fmean(left), fmean(right)
    by_panel = defaultdict(list)
    for k in keys:
        by_panel[rows[k]["panel"]].append(k)
    a, b = (
        [fmean(rows[k][side] for k in group) for group in by_panel.values()]
        for side in ("left", "right")
    )
    deltas = [y - x for x, y in zip(a, b, strict=True)]
    excluded = (
        [fmean(deltas[:i] + deltas[i + 1 :]) for i in range(len(deltas))]
        if len(deltas) > 1
        else []
    )
    events = sum(row["events"] for row in rows.values())
    return {
        "variants": len(keys),
        "panels": len(a),
        "events": events,
        "left": mean_left,
        "right": mean_right,
        "delta": mean_right - mean_left,
        "relative": (mean_right - mean_left) / mean_left if mean_left else None,
        "raw": counts(left, right, material=False),
        "material": counts(left, right),
        "median_delta": median(row["delta"] for row in rows.values()),
        "panel_left": fmean(a),
        "panel_right": fmean(b),
        "panel_delta": fmean(deltas),
        "panel_material": counts(a, b),
        "panel_range_without_one": [min(excluded), max(excluded)] if excluded else None,
        "event_counts": _sum([row["event_counts"] for row in rows.values()]),
        "event_left": sum(row["left"] * row["events"] for row in rows.values())
        / events,
        "event_right": sum(row["right"] * row["events"] for row in rows.values())
        / events,
        "worst_left": max(r["worst_left"] for r in rows.values()),
        "worst_right": max(r["worst_right"] for r in rows.values()),
        "changes": {
            k: _sum([r["changes"][k] for r in rows.values()])
            for k in rows[keys[0]]["changes"]
        },
        "delta_min": min(keys, key=lambda k: rows[k]["delta"]),
        "delta_max": max(keys, key=lambda k: rows[k]["delta"]),
    }


def opportunities(scope: str, ledgers: dict) -> dict:
    """Count opportunities at the point of intervention, before its outcome."""
    if scope != "focused":
        return ledgers[scope]
    # Enabling a focused refit takes effect before the graph-specific gate.
    return {
        key: {"eligible": row["by_stage"]["focused"]["slots"] > 0}
        for key, row in ledgers["no_route"].items()
    }


def contrast(left: dict, right: dict, ledger: dict, *, proposal: bool) -> dict:
    """The training site determines the opportunity subsets before scoring."""
    if left.keys() != right.keys() or ledger.keys() != left.keys():
        raise ValueError("Incomplete cohort")
    tasks = {
        k: compare_task(left[k], right[k]) | {"eligible": bool(ledger[k]["eligible"])}
        for k in sorted(left)
    }
    eligible = {k: v for k, v in tasks.items() if ledger[k]["eligible"]}
    subsets = {"all": describe(tasks), "opportunity": describe(eligible)}
    if proposal:
        triggered = {k: v for k, v in eligible.items() if ledger[k]["details"]["ask"]}
        subsets["requested"] = describe(triggered)
    return {"tasks": tasks, "subsets": subsets}
