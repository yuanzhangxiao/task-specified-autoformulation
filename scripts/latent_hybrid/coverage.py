"""Post-hoc reliability of proposal sets. Never reallocate a numerical fit."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from statistics import fmean

from . import worker


def profile(rows: list[dict]) -> dict:
    """Compute public role coverage without endorsing opposite or extra claims."""
    if not rows:
        raise ValueError("Require at least one attempt, including unusable replies")
    wanted = rows[0]["match"]["wanted"]
    if not wanted or any(v["match"]["wanted"] != wanted for v in rows):
        raise ValueError("Incompatible or missing pathway roles")
    signs = defaultdict(set)
    for r in rows:
        for s in r["states"]:
            signs[(s["driver"], s["target"])].add(
                {"raises": 1, "lowers": -1}[s["effect"]]
            )
    matches = [signs.get((d, t), set()) for d, t, _ in wanted]
    directional = all(
        p and (not required or required in p)
        for p, (_, _, required) in zip(matches, wanted, strict=True)
    )
    opposed = any(len(v) > 1 for v in matches)
    extra = any(v["extra_required"] for v in rows)
    return {
        "usable": bool(signs),
        "endpoints": all(matches),
        "direction": directional,
        "ambiguous": opposed,
        "uncontested": directional and not opposed,
        "strict_roles": directional and not (extra or opposed),
        "unique": sum(map(len, signs.values())),
    }


def summarize(answers: list[dict]) -> dict:
    """Average over equally likely subsets within each document, never across roles."""
    groups = defaultdict(dict)
    for r in answers:
        key = (r["model"], r["mode"], r["document"])
        if r["seed"] in groups[key]:
            raise ValueError("Duplicate seed for a proposal")
        groups[key][r["seed"]] = r
    if not groups or any(set(v) != set(worker.SEEDS) for v in groups.values()):
        raise ValueError("Incomplete seed set")
    result = defaultdict(dict)
    for (name, mode, doc), values in groups.items():
        for procedure in ("strict", "spaces", "separate"):
            key = f"{name}/{mode}/{procedure}"
            scores = {}
            for n in range(1, len(worker.SEEDS) + 1):
                trials = [
                    profile([values[i][procedure] for i in ids])
                    for ids in combinations(worker.SEEDS, n)
                ]
                scores[str(n)] = {k: fmean(s[k] for s in trials) for k in trials[0]}
            result[key][doc] = scores
    return dict(result)


def paired(answers: list[dict]) -> dict:
    """Enumerate pairs from one or both providers. This is a descriptive comparison."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in answers:
        if row["mode"] == "guided":
            groups[row["document"]][row["model"]].append(row)
    if not groups:
        raise ValueError("No guided answers")
    models = sorted(next(iter(groups.values())))
    if len(models) == 1:
        return {}
    if len(models) != 2:
        raise ValueError("Expected two proposers")
    result = defaultdict(dict)
    for doc, pool in groups.items():
        if sorted(pool) != models or any(
            sorted(r["seed"] for r in pool[m]) != sorted(worker.SEEDS) for m in models
        ):
            raise ValueError("Incomplete pair experiment")
        a, b = models
        arms = {
            a: list(combinations(pool[a], 2)),
            b: list(combinations(pool[b], 2)),
            "one_each": [(x, y) for x in pool[a] for y in pool[b]],
            "all": [pool[a] + pool[b]],
        }
        for mode in ("strict", "spaces", "separate"):
            stats = {}
            for arm, pairs in arms.items():
                trials = [profile([x[mode] for x in row]) for row in pairs]
                stats[arm] = {
                    "requests": len(pairs[0]),
                    "choices": len(pairs),
                    "time": fmean(sum(x["seconds"] for x in row) for row in pairs),
                    **{k: fmean(s[k] for s in trials) for k in trials[0]},
                }
            result[mode][doc] = stats
    return dict(result)
