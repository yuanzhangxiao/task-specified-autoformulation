"""Post-decision scoring with denominators for interpretation and verification."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from . import comparison, contract

POLICIES = ("process", "two_step", "direct", *comparison.SETTINGS)
SUPPORT = "supported"
DENY = "conflict"
OPEN = "unresolved"


def entry(row, name):
    """Preserve the fit grade and the text coverage flag separately."""
    return row["cases" if name in comparison.SETTINGS else "earlier"][name]


def verdict(row, name):
    """A detected contradiction remains visible even during a reading dispute."""
    item = entry(row, name)
    if item["supported"]:
        if not item["covered"] or item["grade"] != "supported":
            raise ValueError("Endorsement lacks evidence")
        return SUPPORT
    if item["grade"] in ("conflicting", "bypass"):
        return DENY
    return OPEN


def total(group):
    rows = list(group)
    if not rows:
        return {"n": 0}
    counts = {}
    for name in POLICIES:
        cols = Counter(verdict(r, name) for r in rows)
        counts[name] = {
            **{k: cols[k] for k in (SUPPORT, OPEN, DENY)},
            "incomplete": sum(not entry(r, name)["covered"] for r in rows),
            "bypasses": sum(entry(r, name)["grade"] == "bypass" for r in rows),
        }
    return {"n": len(rows), **counts}


def change(rows, a, b):
    cells = Counter((verdict(r, a), verdict(r, b)) for r in rows)
    return {
        k: {q: cells[k, q] for q in (SUPPORT, DENY, OPEN)}
        for k in (SUPPORT, DENY, OPEN)
    }


def summarize(items: dict):
    records = [(k, t, r) for k, d in items.items() for t, r in d["models"].items()]
    all_rows = [r for k, t, r in records]
    original = [d["models"][d["original"]] for d in items.values()]
    pool = [
        r for k, t, r in records if t in items[k]["selection"]["effects"]["qualified"]
    ]
    near = [r for k, t, r in records if t in items[k]["selection"]["effects"]["band"]]
    policies = {}
    for name in POLICIES:
        batch = [(item["earlier"] | item["selection"])[name] for item in items.values()]
        decisions = [s["primary"] for s in batch]
        if any(
            d["key"] not in s["band"] for d, s in zip(decisions, batch, strict=True)
        ):
            raise ValueError("Forecast outside numerical band")
        policies[name] = {
            "same": sum(
                p["key"] == r["original"]
                for p, r in zip(decisions, items.values(), strict=True)
            ),
            "endorsed": sum(p["supported"] for p in decisions),
            "alternative": sum(s["scientific"] is not None for s in batch),
            "mean_training": fmean(p["loss"] for p in decisions),
            "decisions": dict(Counter(s["decision"] for s in batch)),
        }
    studies = {}
    for k, task in items.items():
        s = task["selection"]["effects"]
        records = task["models"]
        studies[k] = {
            "all": total(records.values()),
            "pool": total(records[t] for t in s["qualified"]),
            "near": total(records[t] for t in s["band"]),
            "original": total([records[task["original"]]]),
            "structural_keys": len({r["signature"] for r in records.values()}),
        }
    return {
        "all": total(all_rows),
        "pool": total(pool),
        "near": total(near),
        "original": total(original),
        "selectors": policies,
        "tasks": studies,
        "changes": {
            s: change(all_rows, s, "effects") for s in POLICIES if s != "effects"
        },
    }


def lookup(row, probe):
    """A held-out, focused property can be checked only after extraction.

    Silence counts as nonbinding only with sufficient complete readings.
    Explicit permission remains separately identifiable.
    """
    if row["issues"] or row["complete_ballots"] < 3:
        return "unresolved"
    found = [a["role"] for a in row["items"] if contract.atom(a) == probe]
    if not found:
        return "silence"
    if len(found) != 1:
        raise ValueError("Repeated proposition")
    role = found[0]
    if role == "entailed":
        return "required"
    return role if role in contract.BINDING | {"optional", "minority"} else "unresolved"


def controls(records, prompts, labels):
    """Unprompted extraction, scored on the focus used by earlier questions."""
    if records.keys() != labels.keys() or sorted(labels) != sorted(
        r["id"] for r in prompts
    ):
        raise ValueError("Unmatched control key")
    out = []
    for r in prompts:
        key = r["id"]
        a = contract.atom(r)
        expected = labels[key]["status"]
        if expected not in {"required", "forbidden", "permitted", "unstated"}:
            raise ValueError("Unexpected judgment")
        reference = expected if expected in contract.BINDING else "optional"
        raw = lookup(records[key], a)
        prediction = "optional" if raw in {"silence", "minority"} else raw
        out.append(
            {
                "id": key,
                "question": a.code(),
                "statement": r["statement"],
                "expected": expected,
                "predicted": raw,
                "reference": reference,
                "role": prediction,
                "correct": prediction == reference,
            }
        )
    return {
        "n": len(out),
        "correct": sum(r["correct"] for r in out),
        "by_role": {
            v: dict(Counter(r["role"] for r in out if r["reference"] == v))
            for v in ("required", "forbidden", "optional")
        },
        "rows": out,
    }


def review(items: dict, roster: dict, judgments: dict):
    """Report all three decisions against all three possible independent judgments."""
    if items.keys() != roster.keys():
        raise ValueError("Review task identities differ")
    panel = {
        (k, tag): items[k]["models"][slot]
        for k, g in roster.items()
        for slot, tag in g.items()
    }
    if (
        not panel
        or panel.keys() != judgments.keys()
        or len(panel) != sum(map(len, roster.values()))
    ):
        raise ValueError("Review denominator mismatch")
    classes = sorted({v["verdict"] for v in judgments.values()})
    data = {
        v: total(panel[i] for i, r in judgments.items() if r["verdict"] == v)
        for v in classes
    }
    return {"n": len(panel), "classes": data, "overall": total(panel.values())}


def changes_of_support(items):
    """Agreements between two correlated policies are not independent replications."""
    out = []
    for k, item in items.items():
        for s, r in item["models"].items():
            a, b = entry(r, "routes"), entry(r, "effects")
            if len(a["checks"]) != len(b["checks"]):
                raise ValueError("Unpaired test")
            for x, y in zip(a["checks"], b["checks"], strict=True):
                if any(x[t] != y[t] for t in ("kind", "source", "target", "role")):
                    raise ValueError("Mismatched questions")
                if x["status"] != y["status"]:
                    out.append(
                        {
                            "key": k,
                            "slot": s,
                            "original": s == item["original"],
                            "kind": x["kind"],
                            "route": x["status"],
                            "effect": y["status"],
                            "reason": y["basis"],
                            "source": x["source"],
                            "target": x["target"],
                        }
                    )
    return out
