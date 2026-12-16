"""Certified training error floors from shared equations and observed schedules.

The score matches discovery_checks.error. A strictly positive lower bound on
one reading need not exclude the overall objective. No optimization result,
test data or assumption about the correct physical equation is used.
"""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from operator import mul

import numpy as np

from autoformalism.research import discovery_checks as checks
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.event_span import Span, contrasts, squared_distance
from autoformalism.research.structural_span import Family

PROTOCOL = "structural-error-1"


def _down(value: Fraction) -> float:
    """Serialize a finite nonnegative lower bound without rounding it up."""
    result = float(value)
    return math.nextafter(result, 0.0) if result > value else result


def _witnesses(
    space: Span, y: np.ndarray, start: int, rows: list, tolerance: float
) -> list:
    """Find sample-level obstructions. Their errors must never be added."""
    size = len(rows)
    normals = list(contrasts(space, size))
    if not normals:
        return []
    # Within an equality group the extreme pair may not belong to the
    # particular nullspace basis. Include it to recover the full range.
    groups = defaultdict(list)
    for j, key in enumerate(zip(*space, strict=True)):
        groups[key].append(j)
    for ids in groups.values():
        if len(ids) > 2:
            data = y[ids]
            k = int(np.argmax(np.ptp(data, axis=0)))
            pair = [0] * size
            pair[ids[int(data[:, k].argmin())]] = -1
            pair[ids[int(data[:, k].argmax())]] += 1
            if any(pair):
                normals.append(tuple(pair))
    ratios = [[float(x).as_integer_ratio() for x in col] for col in y.T]
    scale = max(d for col in ratios for _, d in col)
    columns = [tuple(n * (scale // d) for n, d in col) for col in ratios]
    result = []
    for w in normals:
        norm = sum(map(abs, w))
        numerators = [sum(map(mul, w, col)) for col in columns]
        k = max(range(len(numerators)), key=lambda j: abs(numerators[j]))
        distance = Fraction(abs(numerators[k]), scale * norm)
        if distance <= tolerance:
            continue
        active = [i for i, v in enumerate(w) if v]
        index = start + k
        ids = [rows[i].trajectory_id for i in active]
        readings = {rows[i].trajectory_id: float(y[i, k]) for i in active}
        item = {
            "relation": "equal" if len(ids) == 2 else "linear_combination",
            "weights": {rows[i].trajectory_id: str(w[i]) for i in active},
            "observed": readings,
            "time": rows[0].time[index],
            "index": index,
            "minimum_max_error": _down(distance),
            "tolerance": tolerance,
        }
        if len(ids) == 2:
            a, b = [rows[i] for i in active]
            item["different_initial_readings"] = [
                n for n in sorted(a.targets) if a.targets[n][0] != b.targets[n][0]
            ]
            item["different_supplied_histories"] = [
                n
                for n in sorted(a.inputs | a.auxiliaries)
                if (a.inputs | a.auxiliaries)[n][: index + 1]
                != (b.inputs | b.auxiliaries)[n][: index + 1]
            ] + [n for n in sorted(a.covariates) if a.covariates[n] != b.covariates[n]]
        result.append(item)
    return result


def _group(family: Family, rows: list, scales: dict) -> tuple[dict, dict, dict]:
    """Accumulate disjoint time blocks. Divide by each event's own length."""
    size = len(rows)
    length = len(rows[0].time)
    if size > 32 or size * length > 262144:
        raise OverflowError("Unsupported event count or aligned panel size")
    measurements = {n: np.asarray([r.targets[n] for r in rows]) for n in scales}
    total = dict.fromkeys(scales, Fraction())
    windows = []
    evidence = {n: [] for n in scales}
    for start, end, spaces in family.segments(rows):
        windows.append(
            {
                "start": start,
                "end_exclusive": end,
                "rank": {n: len(spaces[n]) for n in scales},
            }
        )
        for name, sd in scales.items():
            space = spaces[name]
            if len(space) == size:
                continue
            y = measurements[name][:, start:end]
            total[name] += squared_distance(space, y) / (
                (length - 1) * Fraction(sd) ** 2
            )
            evidence[name].extend(
                _witnesses(space, y, start, rows, sd * checks.POINTWISE)
            )
    group = {"events": [r.trajectory_id for r in rows], "windows": windows}
    return total, group, evidence


def _strongest(items: list) -> list:
    """One concise witness of each kind, plus the strongest simple relation."""
    picked = []
    for subset in (
        [i for i in items if i["relation"] == "equal"],
        [i for i in items if i["relation"] != "equal"],
        [
            i
            for i in items
            if len(i["weights"]) == 3
            and max(abs(int(x)) for x in i["weights"].values()) <= 10
        ],
    ):
        if subset:
            item = max(subset, key=lambda x: x["minimum_max_error"])
            if item not in picked:
                picked.append(item)
    return picked


def assess(contract: dict, spec: dict, train: list[dict]) -> dict:
    """Audit one training graph. A zero floor leaves feasibility open."""
    rows = solver._rows(train, "train")
    names = sorted(rows[0].targets)
    if not names or names != sorted(contract["targets"]):
        raise ValueError("Expected the public targets on each training event")
    if any("t" in (r.inputs | r.auxiliaries | r.covariates | r.targets) for r in rows):
        raise ValueError("Time is reserved")
    family = Family(spec, names)
    y = solver._targets(rows, names)
    mag = np.maximum(np.max(abs(y), axis=1), 1e-8)
    sd = np.maximum((y / mag[:, None]).std(axis=1) * mag, 1e-8)
    if not np.isfinite(sd).all():
        raise ValueError("Unresolved scale")
    scales = dict(zip(names, sd.tolist(), strict=True))
    totals = dict.fromkeys(names, Fraction())
    events = defaultdict(list)
    for r in rows:
        events[r.time].append(r)
    groups = []
    omitted = []
    evidence = {n: [] for n in names}
    for time in sorted(events):
        aligned = sorted(events[time], key=lambda r: r.trajectory_id)
        try:
            scores, group, items = _group(family, aligned, scales)
        except OverflowError as error:
            # Nothing from a partially processed group may enter the score.
            omitted.append(
                {"events": [r.trajectory_id for r in aligned], "reason": str(error)}
            )
            continue
        groups.append(group)
        for name in names:
            totals[name] += scores[name] / len(rows)
            evidence[name].extend(items[name])
    witnesses = {n: _strongest(items) for n, items in evidence.items() if items}
    overall = sum(totals.values()) / len(names)
    return {
        "protocol": PROTOCOL,
        "training_only": True,
        "status": ("abstained" if not groups else "partial") if omitted else "complete",
        "training_nmse_lower_bound": _down(overall),
        "per_target": {n: _down(v) for n, v in totals.items()},
        "scales": scales,
        "mean_limit": checks.MEAN_LIMIT,
        "mean_excluded": overall > checks.MEAN_LIMIT,
        "point_tolerance_sd": checks.POINTWISE,
        "pointwise_excluded": bool(witnesses),
        "witnesses": witnesses,
        "groups": groups,
        "omitted": omitted,
    }


def feedback(report: dict) -> dict:
    """Keep a proved obstruction separate from any solver-based recommendation."""
    summary = {
        k: v for k, v in report.items() if k not in {"groups", "omitted", "scales"}
    }
    if report["mean_excluded"]:
        action = "review_for_mean_limit"
    elif report["pointwise_excluded"]:
        action = "review_for_local_fidelity"
    elif report["status"] != "complete":
        action = "incomplete"
    else:
        action = "no_exclusion_proved"
    return summary | {
        "action": action,
        "optimizer_convergence_assessed": False,
        "scope": (
            "Shared equations and public initialization on the supplied training data. "
            "A witness requires an error on at least one listed event. "
            "It does not identify a unique repair."
        ),
    }
