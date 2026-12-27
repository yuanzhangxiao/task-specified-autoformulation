"""Separate changes of reading from changes of model at identical fit budgets."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from scripts.process_evidence import interpret

from . import comparison


def roles(system: dict) -> dict:
    """Do not ascribe missed edits to optionality when a trigger was disputed."""
    mapping = {interpret.identity(c): c["role"] for c in system["scope"]["clauses"]}
    counts = Counter()
    actual = Counter()
    changed = set()
    for slot in system["assignments"]:
        origins = slot["origins"]
        due = {mapping[tuple(v)] for v in origins}
        if not due or slot["used"] not in {slot["control"], slot["revision"]}:
            raise ValueError("Invalid trigger assignment")
        keep = slot["used"] == slot["revision"]
        if keep != ("required" in due):
            raise ValueError("Wrong trigger membership")
        if not keep:
            changed.update(due)
        reason = "retained" if keep else " + ".join(sorted(due))
        counts[reason] += 1
        actual[
            " + ".join(sorted({f"{v[-1]} ({mapping[tuple(v)]})" for v in origins}))
        ] += 1
    group = " + ".join(sorted(changed)) if changed else "unchanged"
    return {"tag": group, "slots": dict(counts), "triggers": dict(actual)}


def delta(s: dict):
    policies = s["table"]

    def get(name):
        return policies[name + "/primary"]

    full = get("combined")
    limited = get("required_only")
    old = get("previous_revision")
    fixed = s["trials"][old["key"]]
    if fixed["previous"]["supported"] != old["supported"]:
        raise ValueError("Unmatched old endorsement")
    status = roles(s)
    if status["tag"] == "unchanged" and full["key"] != limited["key"]:
        raise ValueError("No optional change but different model")
    return {
        "system": s["system"],
        **status,
        "origins": [
            origin
            for row in s["assignments"]
            if row["revision"] == full["key"]
            for origin in row["origins"]
        ],
        "previous": old["supported"],
        "hold": fixed["current"]["supported"],
        "final": full["supported"],
        "reselected": full["key"] != old["key"],
        "change": full["validation"] - old["validation"],
        "gain": limited["validation"] - full["validation"],
        "control_gain": get("control")["validation"] - full["validation"],
    }


def contrast(systems: list[dict]):
    """Include systems with zero change in the signed validation difference."""
    entries = [delta(s) for s in systems]
    if not systems or len({r["system"] for r in entries}) != len(entries):
        raise ValueError("Missing or duplicated system")
    parts = {}
    for g in sorted({r["tag"] for r in entries}):
        rows = [r for r in entries if r["tag"] == g]
        parts[g] = {
            "systems": [r["system"] for r in rows],
            "mean_contribution": fmean(
                r["gain"] if r["tag"] == g else 0 for r in entries
            ),
            "replaced": sum(
                v for r in rows for n, v in r["slots"].items() if n != "retained"
            ),
        }
    return {
        "rows": entries,
        "parts": parts,
        "total_gain": fmean(r["gain"] for r in entries),
        "over_refits": fmean(r["control_gain"] for r in entries),
        **{
            k: sum(r[k] for r in entries)
            for k in ("previous", "hold", "final", "reselected")
        },
    }


def columns(data: dict, prefix=""):
    """Leave historical policies unaltered and namespace any prospective reader."""
    key = {}
    for name in data["table"]:
        arm = name.split("/")[0]
        if arm in comparison.GROUPS:
            key[name] = prefix + name
        elif arm in comparison.PREVIOUS:
            key[name] = name
        else:
            raise ValueError("Unknown policy")
    return key


def traces(a: list[dict], b: list[dict]):
    """Store once only if identical records are given the same identity."""
    if not a or len(a) != len(b):
        raise ValueError("Unmatched curves")
    out = []
    for x, y in zip(a, b, strict=True):
        if x | {"models": {}} != y | {"models": {}}:
            raise ValueError("Different validation or training events")
        u, v = x["models"], y["models"]
        if any(u[k] != v[k] for k in u.keys() & v.keys()):
            raise ValueError("Same fit, different curve")
        out.append(x | {"models": u | v})
    return out


def join(a: dict, b: dict):
    """Combine two sealed results without letting either one choose the other."""
    expected = ("key", "system", "aliases", "targets", "scale", "settings", "eligible")
    if any(a[k] != b[k] for k in expected):
        raise ValueError("Mismatched task, normalization or candidate roster")
    for k in ("formal", "inputs"):
        if a["scope"][k] != b["scope"][k]:
            raise ValueError("Changed formal requirements")
    for k in ("control", "combined"):
        if a["charges"][k] != b["charges"][k]:
            raise ValueError("Changed matched fitting work")
    old = columns(a)
    new = columns(b, "direct_")
    overlap = old.keys() & {k for k, v in new.items() if k == v}
    for k in overlap:
        if a["table"][k] != b["table"][k]:
            raise ValueError("Different historical score")
    baseline = {
        (e["policy"], e["slot"]): e for e in a["events"] if e["policy"] in overlap
    }
    if baseline != {
        (e["policy"], e["slot"]): e for e in b["events"] if e["policy"] in overlap
    }:
        raise ValueError("Different historical event scores")
    extra = [
        e | {"policy": new[e["policy"]]}
        for e in b["events"]
        if e["policy"] not in overlap
    ]
    trials = {}
    for k in sorted(a["trials"].keys() | b["trials"].keys()):
        x, y = (r["trials"].get(k) for r in (a, b))
        if (
            x
            and y
            and any(
                x[v] != y[v]
                for v in (
                    "equation",
                    "label",
                    "loss",
                    "previous",
                    "earlier_checks",
                    "strict",
                )
            )
        ):
            raise ValueError("Changed realization")
        trials[k] = {
            v: (x or y)[v]
            for v in (
                "equation",
                "label",
                "loss",
                "previous",
                "strict",
                "earlier_checks",
            )
        }
    return {
        **{k: a[k] for k in expected},
        "table": a["table"] | {new[k]: row for k, row in b["table"].items()},
        "events": a["events"] + extra,
        "trials": trials,
        **{k: traces(a[k], b[k]) for k in ("training", "validation")},
        "analysis": {
            name: {
                "delta": delta(item),
                **{k: item[k] for k in ("scope", "charges", "pool", "votes")},
            }
            for name, item in (("paired", a), ("direct", b))
        },
    }
