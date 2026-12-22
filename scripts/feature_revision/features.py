"""Count physically distinct successes and enforce the old individual protections."""

from __future__ import annotations

from collections import defaultdict

from autoformalism.research.fit_protection import ROUND_OFF
from scripts.coupled_revision import review
from scripts.protected_rehearsal import policy, shapes

KINDS = {"end": ("end",)}
for _sign in ("high", "low"):
    for _name, _tests in (
        ("height", ("level", "extreme")),
        ("timing", ("time",)),
        (
            "pattern",
            (
                "turn1",
                "turn2",
                "turn3",
                "swing_first",
                "swing_second",
                "own_first",
                "own_second",
            ),
        ),
    ):
        KINDS[f"{_sign}_{_name}"] = tuple(f"{_sign}_{t}" for t in _tests)


def _groups(report: dict):
    """A predicted peak at the wrong time can pass the height test independently."""
    seen = set()
    for item in report["shapes"]:
        row, col = item["row"], item["output"]
        tests = item["tests"]
        if (row, col) in seen:
            raise ValueError("Repeated feature record")
        seen.add((row, col))
        remaining = set(tests)
        for kind, keys in KINDS.items():
            if not remaining.intersection(keys):
                continue
            if not remaining.issuperset(keys):
                raise ValueError("Incomplete measured feature")
            remaining.difference_update(keys)
            yield row, col, kind, [k for k in keys if not tests[k]["ok"]]
        if remaining:
            raise ValueError("Unrecognized feature check")


def summarize(report: dict) -> dict:
    """Make denominators explicit, including unsuccessful forecasts."""
    counts = defaultdict(lambda: [0, 0])
    for _, _, kind, failed in _groups(report):
        counts[kind][0] += int(not failed)
        counts[kind][1] += 1
    return dict(counts)


def groups(report: dict) -> list[dict]:
    """Rank by recurrence across different events and then by failure fraction."""
    misses = defaultdict(list)
    total = defaultdict(int)
    for row, col, kind, failed in _groups(report):
        total[col, kind] += 1
        for k in failed:
            misses[col, kind].append({"row": row, "output": col, "key": k})
    proposals = [
        {
            "kind": kind,
            "output": col,
            "applicable": total[col, kind],
            "misses": len({f["row"] for f in focus}),
            "focus": sorted(focus, key=lambda f: f["row"]),
        }
        for (col, kind), focus in misses.items()
    ]
    return sorted(
        proposals,
        key=lambda p: (
            -p["misses"],
            p["applicable"],
            p["output"],
            list(KINDS).index(p["kind"]),
        ),
    )


def _passed(report: dict) -> tuple[set, set]:
    whole = set()
    tests = set()
    for row, col, kind, failed in _groups(report):
        if not failed:
            whole.add((row, col, kind))
        for k in KINDS[kind]:
            if k not in failed:
                tests.add((row, col, k))
    return whole, tests


def gains(group: dict, comparisons: list[tuple[dict, dict]]) -> dict:
    """Credit only the same new successes on every required numerical grid."""
    if not comparisons:
        raise ValueError("No numerical comparison")
    changes = []
    for before, after in comparisons:
        shapes.lost(before, after)  # Verify the two sets of measured tests match.
        a, b = _passed(before)
        x, y = _passed(after)
        changes.append((x - a, y - b))
    complete = set.intersection(*(v[0] for v in changes))
    tests = set.intersection(*(v[1] for v in changes))
    keys = {(r["row"], r["output"], r["key"]) for r in group["focus"]}
    events = {i for i, j, k in keys if (i, j, group["kind"]) in complete}
    return {
        "events": sorted(events),
        "focal": len(events),
        "complete": len(complete),
        "partial": len(keys & tests),
        "individual": len(tests),
    }


def guard(before: dict, after: dict) -> list[str]:
    """One common guard on both grids, separate from the desired feature gain."""
    issues = set(review.lost(before, after))
    issues.update(shapes.lost(before, after))
    cap = before["nmse"] + min(policy.ABS, policy.REL * before["nmse"])
    if after["nmse"] > cap + ROUND_OFF:
        issues.add("aggregate_loss")
    return sorted(issues)


def audit(
    group: dict,
    references: list[dict],
    check: dict,
    coarse_base: dict,
    coarse: dict | None,
) -> dict:
    """Preserve every commitment from the common prefix and the current model."""
    issues = set(check["problems"])
    result = {}
    if "report" not in check or coarse is None:
        issues.add("no_replay")
    else:
        after = check["report"]
        for ref in references[:-1]:
            issues.update(review.lost(ref, after))
            issues.update(shapes.lost(ref, after))
        before = references[-1]
        issues.update(guard(before, after))
        issues.update("check/" + q for q in guard(coarse_base, coarse))
        result = gains(group, [(before, after), (coarse_base, coarse)])
    return {"violations": sorted(issues), "gains": result}
