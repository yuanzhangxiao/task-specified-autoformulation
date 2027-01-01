"""Independent arithmetic for paired synthetic forecasts, outside the estimator."""

from __future__ import annotations

from math import fsum, isfinite
from statistics import median

import numpy as np

PAIRS = {"A": (("0", "2"), ("1", "3")), "B": (("0", "1"), ("2", "3"))}
SLOTS = ("0", "1", "2", "3")
METRICS = ("nmse", "A", "B")
CONTRASTS = (
    ("joint", "reference"),
    ("numerical", "reference"),
    ("structural", "reference"),
    ("joint", "structural"),
    ("joint", "numerical"),
    ("numerical_fine", "numerical"),
    ("joint_fine", "joint"),
    ("numerical_fine", "reference"),
    ("joint_fine", "reference"),
    ("screen", "unchanged"),
    ("regenerate", "unchanged"),
    ("regenerate", "screen"),
)


def mean(values):
    values = list(values)
    if not values or not all(isfinite(x) for x in values):
        raise ValueError("Incomplete comparison")
    return fsum(values) / len(values)


def variances(train):
    """Include initial measurements, irrespective of unequal training event lengths."""
    if not train or not train[0]["targets"]:
        raise ValueError("No measured targets")
    keys = train[0]["targets"].keys()
    if any(t["targets"].keys() != keys for t in train):
        raise ValueError("Changed target roster")
    scales = {}
    for k in sorted(keys):
        levels = [x for r in train for x in r["targets"][k]]
        center = mean(levels)
        v = mean((x - center) ** 2 for x in levels)
        if v <= 0:
            raise ValueError("Undefined normalized error")
        scales[k] = v
    return scales


def scores(responses, truth, scales):
    """One assignment and arm. Difference the residuals to score a paired response."""
    if (
        set(responses) != set(SLOTS)
        or truth.keys() != scales.keys()
        or any(len(v) != len(SLOTS) for v in truth.values())
    ):
        raise ValueError("Incomplete prediction or truth roster")
    events, err = {}, {}
    grid = None
    for slot in SLOTS:
        guess = responses[slot]["forecast"]["curve"]
        if grid is None:
            grid = guess["time"]
        if (
            guess["time"] != grid
            or len(grid) < 2
            or guess["targets"].keys() != scales.keys()
        ):
            raise ValueError("Wrong observation grid or signals")
        e = {}
        for key, v in scales.items():
            a, b = guess["targets"][key], truth[key][int(slot)]
            if (
                len(a) != len(grid)
                or len(b) != len(grid)
                or a[0] != b[0]
                or not isfinite(a[0])
                or not isfinite(v)
                or v <= 0
            ):
                raise ValueError("Invalid start, grid or normalization")
            e[key] = [x - y for x, y in zip(a[1:], b[1:], strict=True)]
        err[slot] = e
        targets = {
            k: mean(x * x for x in values) / scales[k] for k, values in e.items()
        }
        events[slot] = {"targets": targets, "nmse": mean(targets.values())}
    effects = {}
    for axis, pairs in PAIRS.items():
        detail = {}
        for i, j in pairs:
            detail[f"{i}-{j}"] = {
                k: mean((x - y) ** 2 for x, y in zip(err[i][k], err[j][k], strict=True))
                / v
                for k, v in scales.items()
            }
        effects[axis] = {
            "pairs": detail,
            "nmse": mean(mean(row.values()) for row in detail.values()),
        }
    return {
        "events": events,
        "nmse": mean(q["nmse"] for q in events.values()),
        "effects": effects,
    }


def metrics(row):
    return {"nmse": row["nmse"], **{k: v["nmse"] for k, v in row["effects"].items()}}


def aggregate(cases):
    """Repetitions receive equal weight *within* a system."""
    roster = None
    systems = {}
    for name, c in cases.items():
        if roster is None:
            roster = set(c)
        if set(c) != roster or not c:
            raise ValueError("Policy or repetition missing")
        systems[name] = {}
        for key in sorted({k.split(".")[0] for k in c}):
            group = [
                metrics(v) for arm, v in sorted(c.items()) if arm.split(".")[0] == key
            ]
            systems[name][key] = {y: mean(r[y] for r in group) for y in METRICS}
    if not systems:
        raise ValueError("Empty comparison")
    return systems


def counts(a, b):
    """Count raw increases as well as tie-band and material changes, with overlap."""
    pairs = list(zip(a, b, strict=True))
    if not pairs:
        raise ValueError("Missing pair")
    signed = [x - y for x, y in pairs]
    tolerances = [1e-10 * max(1.0, abs(x), abs(y)) for x, y in pairs]
    won = sum(x - y < -t for (x, y), t in zip(pairs, tolerances, strict=True))
    lost = sum(x - y > t for (x, y), t in zip(pairs, tolerances, strict=True))
    return {
        "n": len(pairs),
        "win": won,
        "loss": lost,
        "tie": len(pairs) - won - lost,
        "equal": sum(x == y for x, y in pairs),
        "positive": sum(x > y for x, y in pairs),
        "material_win": sum(y - x > max(0.0001, 0.05 * y) for x, y in pairs),
        "material_loss": sum(x - y > max(0.0001, 0.05 * y) for x, y in pairs),
        "left": mean(x for x, _ in pairs),
        "right": mean(y for _, y in pairs),
        "mean": mean(signed),
        "median": median(signed),
        "min": min(signed),
        "max": max(signed),
    }


def sensitivity(left, right, families):
    """Resample entire clusters. Keep the system weighting when cluster sizes differ."""
    names = sorted(families)
    if not names or left.keys() != families.keys() or right.keys() != families.keys():
        raise ValueError("Paired roster mismatch")
    groups = sorted(set(families.values()))
    if len(groups) < 2:
        raise ValueError("Need two or more families")
    a = [left[k] for k in names]
    b = [right[k] for k in names]
    summary = counts(a, b)
    sums = []
    for f in groups:
        subset = [k for k in names if families[k] == f]
        sums.append(
            [
                fsum(left[k] - right[k] for k in subset),
                fsum(right[k] for k in subset),
                len(subset),
            ]
        )
    index = np.random.default_rng(30122026).integers(
        0, len(groups), size=(20000, len(groups))
    )
    values = np.array(sums)
    num, denom, size = values[index].sum(axis=1).T
    leave = {
        f: mean(left[k] - right[k] for k in names if families[k] != f) for f in groups
    }

    def interval(x):
        return np.quantile(x, [0.025, 0.975], method="linear").tolist()

    return summary | {
        "relative": summary["mean"] / summary["right"]
        if summary["right"] > 0
        else None,
        "omit_family": leave,
        "interval": interval(num / size),
        "relative_interval": interval(num / denom) if (denom > 0).all() else None,
        "increased": [k for k in names if left[k] > right[k]],
    }


def compare(systems, families):
    """Prespecified pairwise comparisons and the difference of differences."""
    result = {}
    for new, old in CONTRASTS:
        contrast = {}
        for y in METRICS:
            contrast[y] = sensitivity(
                {k: r[new][y] for k, r in systems.items()},
                {k: r[old][y] for k, r in systems.items()},
                families,
            )
        result[new + "-" + old] = contrast
    diffs = {}
    for y in METRICS:
        x = {
            k: (v["joint"][y] - v["structural"][y])
            - (v["numerical"][y] - v["reference"][y])
            for k, v in systems.items()
        }
        d = sensitivity(x, dict.fromkeys(x, 0), families)
        diffs[y] = {k: d[k] for k in ("mean", "median", "omit_family", "interval")}
    return {"contrasts": result, "interaction": diffs}
