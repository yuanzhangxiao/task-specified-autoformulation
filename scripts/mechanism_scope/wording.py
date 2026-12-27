"""Score blind pairs and old wording controls after prediction has ended."""

from __future__ import annotations

from collections import Counter, defaultdict

from . import compiler

QUADRANTS = {"required", "forbidden", "permitted", "unstated"}


def role(status: str) -> str:
    if status in compiler.OPTIONAL:
        return "optional"
    if status in compiler.DISPUTED:
        return "undecided"
    if status not in {"required", "forbidden"}:
        raise ValueError("Unknown verdict")
    return status


def summary(rows: list[dict]) -> dict:
    """Include unresolved and incorrect decisions in every denominator."""
    by = {}
    for expected in sorted({r["reference"] for r in rows}):
        entries = [r for r in rows if r["reference"] == expected]
        by[expected] = {
            "n": len(entries),
            "exact": sum(r["read"] == expected for r in entries),
            "role": sum(role(r["read"]) == role(expected) for r in entries),
            "votes": dict(Counter(r["read"] for r in entries)),
        }

    def binding(r, k):
        return role(r[k]) in {"required", "forbidden"}

    return {
        "n": len(rows),
        "exact": sum(v["exact"] for v in by.values()),
        "role": sum(v["role"] for v in by.values()),
        "overreach": sum(
            not binding(r, "reference") and binding(r, "read") for r in rows
        ),
        "missed": sum(binding(r, "reference") and not binding(r, "read") for r in rows),
        "reversed": sum(
            binding(r, "reference")
            and binding(r, "read")
            and r["read"] != r["reference"]
            for r in rows
        ),
        "unanimous": sum(len(set(r["votes"])) == 1 for r in rows),
        "by_truth": by,
    }


def blind(rows: list[dict], labels: dict):
    """The pair labels and references are never included in a model request."""
    pairs = defaultdict(list)
    cases = []
    if (
        not rows
        or len(rows) != len(labels)
        or {r["identifier"] for r in rows} != labels.keys()
    ):
        raise ValueError("Mismatched blind statements")
    for row in rows:
        key = row["identifier"]
        expected = labels[key]
        if (
            row["panel"] != "blind"
            or expected["status"] not in QUADRANTS
            or not expected["pair"]
        ):
            raise ValueError("Invalid independent key")
        obs = {
            "id": key,
            "reference": expected["status"],
            "pair": expected["pair"],
            "why": expected["reason"],
            "read": row["status"],
            **{k: row[k] for k in ("statement", "votes", "aliases", "probe")},
        }
        cases.append(obs)
        pairs[obs["pair"]].append(obs)
    if any(len(g) != 2 for g in pairs.values()):
        raise ValueError("Expected two statements per pair")
    score = summary(cases)
    score.update(
        pairs=len(pairs),
        paired_exact=sum(
            all(r["read"] == r["reference"] for r in g) for g in pairs.values()
        ),
        paired_role=sum(
            all(role(r["read"]) == role(r["reference"]) for r in g)
            for g in pairs.values()
        ),
    )
    return {"results": score, "rows": cases}


def old_controls(book: dict, prior: dict):
    """Older controls only asked whether the positive statement was required."""
    index = {
        (row["panel"], row["identifier"]): row
        for row in book["rows"]
        if row["panel"] in ("original", "contrast")
    }
    results = defaultdict(list)
    for test in prior["controls"]:
        group = {"controls": "original", "fresh": "contrast"}[test["panel"]]
        row = index.pop((group, str(test["index"])))
        if (
            row["probe"]["kind"] != test["kind"]
            or row["statement"] != test["record"]["quote"]
        ):
            raise ValueError("Mixed authored controls")
        target = "required" if test["expected"] else "allowed"
        current = role(row["status"])
        result = {
            "earlier": test["original"],
            "omission": test["critique"],
            "scoped": "allowed" if current in {"forbidden", "optional"} else current,
        }
        results[group].append(
            {
                "reference": target,
                "id": row["identifier"],
                "statement": row["statement"],
                "kind": test["kind"],
                **result,
            }
        )
    if index or sum(map(len, results.values())) != len(prior["controls"]):
        raise ValueError("Changed control membership")
    return {
        group: {
            "results": {
                "n": len(data),
                **{
                    method: sum(r[method] == r["reference"] for r in data)
                    for method in ("earlier", "omission", "scoped")
                },
            },
            "rows": data,
        }
        for group, data in results.items()
    }
