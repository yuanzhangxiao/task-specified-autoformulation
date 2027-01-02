"""Pair at the assignment and command levels. Average repetitions within systems."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum

from scripts.information_revision import comparison as c

from . import effects, selector

PAIRS = (
    ("crossfit", selector.BASE),
    ("crossfit", "pool"),
    ("pool", "continuation"),
    ("pool", "rebuild"),
    ("continuation", selector.BASE),
    ("rebuild", selector.BASE),
)
METRICS = ("nmse", "A", "B", *effects.AXES)


def flat(row):
    return c.metrics(row) | row["decomposition"]


def fused(batches):
    """Each design is a single unit even if one model used several substitutes."""
    if not batches or (len(batches) > 1 and set(batches) != {"ordinary", "stress"}):
        raise ValueError("Keep original designs separate")
    labels = set()
    blocks = defaultdict(list)
    for _, cases in batches.items():
        for system, arms in cases.items():
            for tag, q in arms.items():
                name, rep = tag.split(".")
                labels.add((name, rep))
                blocks[system, rep, name].append(flat(q))
    reps = {r for _, r in labels}
    systems = {s for s, _, _ in blocks}
    if (
        not reps
        or not systems
        or any(
            len(blocks[s, r, k]) != len(batches)
            for s in systems
            for r in reps
            for k in selector.ARMS
        )
        or {n for n, _ in labels} != set(selector.ARMS)
    ):
        raise ValueError("Incomplete joint cohort")
    assignments = {
        key: {metric: c.mean(row[metric] for row in group) for metric in METRICS}
        for key, group in sorted(blocks.items())
    }
    means = {
        k: {
            m: {
                s: c.mean(assignments[s, r, k][m] for r in sorted(reps))
                for s in sorted(systems)
            }
            for m in METRICS
        }
        for k in selector.ARMS
    }
    return assignments, means


def aligned(batches, left, right):
    """Keep every command, including unsuccessful model attempts."""
    for b, h in sorted(batches.items()):
        for s, arms in h.items():
            for rep in sorted({a.split(".")[1] for a in arms}):
                a, z = (arms[f"{name}.{rep}"] for name in (left, right))
                yield b, s, rep, a, z


def paired(batches, assignments, left, right):
    events = []
    changes = defaultdict(list)
    contrasts = []
    targets = []
    same_curve = 0
    support = Counter()
    service = Counter()
    shapes = Counter()
    offsets = Counter()
    higher = []
    worse_directions = []
    for b, s, r, a, z in aligned(batches, left, right):
        for slot in c.SLOTS:
            v, w = (row["events"][slot] for row in (a, z))
            x, y = v["nmse"], w["nmse"]
            events.append((x, y))
            targets.extend((q, w["targets"][k]) for k, q in v["targets"].items())
            same_curve += int(v["curve"] == w["curve"])
            key = f"{w['route']}->{v['route']}"
            changes[key].append(x - y)
            service[key] += 1
            support[f"{w['supported']}->{v['supported']}"] += 1
            if x > y:
                higher.append([b, s, r, slot, x - y])
        for k in c.PAIRS:
            for pair, v in a["peaks"][k].items():
                for name, item in v["targets"].items():
                    old = z["peaks"][k][pair]["targets"][name]
                    contrasts.append(
                        (
                            a["effects"][k]["pairs"][pair][name],
                            z["effects"][k]["pairs"][pair][name],
                        )
                    )
                    if item != old:
                        shapes[f"{old['label']}->{item['label']}"] += 1
                        if old["label"] == "same" and item["label"] != "same":
                            worse_directions.append([b, s, r, k, pair, name])
                        if (t := item["steps"]) is not None and (
                            u := old["steps"]
                        ) is not None:
                            offsets[
                                "later"
                                if abs(t) > abs(u)
                                else "closer"
                                if abs(t) < abs(u)
                                else "equal"
                            ] += 1
    ll = [
        (v["nmse"], assignments[s, r, right]["nmse"])
        for (s, r, k), v in assignments.items()
        if k == left
    ]
    return {
        "fits": c.counts(*zip(*ll, strict=True)),
        "events": c.counts(*zip(*events, strict=True)),
        "targets": c.counts(*zip(*targets, strict=True)),
        "contrasts": c.counts(*zip(*contrasts, strict=True)),
        "unchanged_curves": same_curve,
        "service": dict(service),
        "support": dict(support),
        "contributions": {k: fsum(v) / len(events) for k, v in changes.items()},
        "event_increases": higher,
        "lost_sign": worse_directions,
        "direction_of_changed": dict(shapes),
        "absolute_time_errors": dict(offsets),
    }


def aggregate(batches, families, other):
    assignments, means = fused(batches)
    if set(families) != set(next(iter(means.values()))["nmse"]):
        raise ValueError("Wrong family labels")
    summary = {"arm": {}, "comparisons": {}}
    checks = []
    for name, metric in means.items():
        events = [
            event
            for group in batches.values()
            for arms in group.values()
            for tag, row in arms.items()
            if tag.split(".")[0] == name
            for event in row["events"].values()
        ]
        row = {k: c.mean(d.values()) for k, d in metric.items()} | {
            "route": dict(Counter(e["route"] for e in events)),
            "supported": sum(t["supported"] for t in events),
            "n_events": len(events),
        }
        checks.append(effects.compare(row, other["arm"][name]))
        summary["arm"][name] = row
    for a, b in PAIRS:
        label = a + "-" + b
        stat = paired(batches, assignments, a, b)
        want = other["contrasts"][label]
        detail = want["detail"]
        for our, their in [
            ("contributions", "service_contribution"),
            ("service", "service"),
            ("support", "support"),
        ]:
            checks.append(effects.compare(stat[our], detail[their]))
        for k in METRICS:
            # Verify paired change, robustness to family removal and cluster intervals.
            x, y = means[a][k], means[b][k]
            v = c.sensitivity(x, y, families)
            bench = want[k]
            for ours, theirs in [
                ("mean", "mean_change"),
                ("median", "median_change"),
                ("relative", "relative"),
                ("interval", "absolute"),
                ("relative_interval", "relative_interval"),
                ("omit_family", "omit_family"),
                ("increased", "increases"),
            ]:
                checks.append(effects.compare(v[ours], bench[theirs]))
            for sid, left in x.items():
                checks.append(
                    effects.compare(left - y[sid], bench["systems"][sid]["delta"])
                )
            stat[k] = v
        summary["comparisons"][label] = stat
    summary["numeric_checks"] = sum(n for n, _ in checks)
    summary["max_abs_error"] = max(d for _, d in checks)
    return summary, assignments, means
