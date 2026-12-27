"""Describe fixed decisions. This module is never imported by fitting or grading."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise

from . import selection, witness

PRIMARY = "effects"
VIEWS = ("declared", "complete")


def identity(entry: dict | None) -> str | None:
    return entry["key"] if entry and entry["grade"] != "no_model" else None


def choice(row: dict) -> dict:
    """Compare identities separately for prediction, endorsement and provisional use."""
    alt = row["scientific_first"]
    pick = alt["choice"]
    primary = row["primary"] if identity(row["primary"]) is not None else None
    established = alt["status"] == "supported"
    if (
        bool(established) != bool(row["scientific"])
        or bool(pick) != (alt["status"] in ("supported", "provisional"))
        or (
            pick
            and (pick["supported"] != established or pick["key"] not in alt["tier"])
        )
        or (primary and primary["key"] not in row["band"])
    ):
        raise ValueError("Inconsistent disclosure")
    return {
        "policy": row["decision"],
        "reference": identity(row["reference"]),
        "forecast": identity(primary),
        "forecast_loss": primary and primary["loss"],
        "forecast_grade": primary and primary["grade"],
        "forecast_supported": bool(primary and primary["supported"]),
        "forecast_change": identity(primary) != identity(row["reference"]),
        "original_science": identity(row["scientific"]),
        "status": alt["status"],
        "feasible": alt["feasible"],
        "min_unresolved": alt["min_unresolved"],
        "choice": identity(pick),
        "choice_loss": pick and pick["loss"],
        "endorsement_change": established
        and identity(pick) != identity(row["scientific"]),
        "different_from_forecast": bool(pick and identity(pick) != identity(primary)),
        "outside": bool(pick and pick["key"] not in row["band"]),
        "difference": pick["loss"] - primary["loss"] if pick and primary else None,
    }


def public_path(model: dict, ctx: dict) -> dict:
    """A qualified finding about the predicate alone need not settle the named role."""
    reassess = witness.role_audit(model, ctx)
    flags, paths = reassess["scope_flags"], reassess["paths"]
    reasons = sorted({r["reason"] for r in flags})
    statuses = {p["status"] for p in paths.values()}
    return {
        "scope": ", ".join(reasons),
        "ordered": next(
            (s for s in ("conflict", "unresolved", "consistent") if s in statuses), None
        ),
        "paths": paths,
    }


def assignment(row: dict, ctx: dict) -> dict:
    """Summarize a selection pool, with a distinct total for the larger grade roster."""
    models = row["models"]
    policies = row["selection"]
    pool = policies[PRIMARY]["declared"]["qualified"]
    if not set(pool) <= models.keys() or any(
        sorted(x["qualified"]) != sorted(pool)
        for v in policies.values()
        for x in v.values()
    ):
        raise ValueError("Changed selection pool")
    role = {k: public_path(m, ctx) for k, m in models.items()}
    changes = Counter()
    for a, b in pairwise(("routes", "effects", "analytic")):
        for m in models.values():
            left, right = (m["cases"][t]["grade"] for t in (a, b))
            if left != right:
                changes[f"{a} to {b} / {left} to {right}"] += 1
    stats = {}
    for mode, d in policies.items():
        stats[mode] = {
            "total": dict(Counter(m["cases"][mode]["grade"] for m in models.values())),
            "pool": d["declared"]["counts"],
            "choices": {k: choice(x) for k, x in d.items()},
        }
    missing = row["scope"]["coverage"]["unbound"]
    return {
        "models": len(models),
        "pool": len(pool),
        "band": len(policies[PRIMARY]["declared"]["band"]),
        "dropped": len(row.get("rejected", {})),
        "incomplete": missing,
        "executable": len(row["scope"]["checks"]),
        "modes": stats,
        "changes": dict(changes),
        "role": role,
    }


def view(stats: dict, scope="declared", mode=PRIMARY) -> dict:
    return stats["modes"][mode]["choices"][scope]


def summarize(rows: list[dict], scope="declared", mode=PRIMARY) -> dict:
    """Count condition-level decisions separately from grades of individual vectors."""
    counts, decisions, outcomes, grades, totals, changes = (Counter() for _ in range(6))
    for row in rows:
        x = view(row, scope, mode)
        decisions[x["policy"]] += 1
        outcomes[x["status"]] += 1
        for field in ["models", "pool", "dropped", "band"]:
            counts[field] += row[field]
        counts["conditions"] += 1
        counts["complete"] += int(not row["incomplete"])
        for field in (
            "forecast_supported",
            "forecast_change",
            "endorsement_change",
            "different_from_forecast",
            "outside",
        ):
            counts[field] += x[field]
        grades.update(row["modes"][mode]["pool"])
        totals.update(row["modes"][mode]["total"])
        changes.update(row["changes"])
    return dict(counts) | {
        "decisions": dict(decisions),
        "outcomes": dict(outcomes),
        "grades": dict(grades),
        "all_grades": dict(totals),
        "changes": dict(changes),
    }


def cross(table: list[dict]) -> dict:
    """Three policy arms and the path-only admission control."""
    return {
        k: {
            v: summarize(table, v, k)
            for v in (VIEWS if k != "formal" else ("declared",))
        }
        for k in selection.MODES
    }


def behavior(item: dict) -> dict:
    rows = item["entries"]
    tally = Counter(e["grade"] for e in rows)
    if tally != Counter(item["counts"]["checks"]):
        raise ValueError("Independent check count changed")
    counts = dict(tally)
    known = {"agrees", "differs", "fails"}
    return {
        "entries": len(rows),
        "tally": counts,
        "all_agree": bool(rows) and set(tally) == {"agrees"},
        "discrepancy": bool(set(tally) & {"differs", "fails"}),
        "open": bool(set(tally) - known) or not rows,
    }


def common_checks(previous: dict, supplied: dict) -> Counter:
    """Compare only identical executable assertions, retaining the same modality."""

    def by_key(item):
        return {
            (q["kind"], q["source"], q["target"], q["role"]): q["status"]
            for q in item["checks"]
            if q["kind"] != "formal_paths"
        }

    old = by_key(previous)
    new = by_key(supplied)
    return Counter((old[k] + " / " + new[k]) for k in old.keys() & new.keys())


def reading_grades(before: dict, after: dict, complete: bool) -> dict:
    """Use symmetric reporting gates. Empty readings never count as successes."""
    result = {}
    for reader, r, covered in (
        ("qwen", before, before["covered"]),
        ("independent", after, complete),
    ):
        present = any(q["kind"] != "formal_paths" for q in r["checks"])
        for scope, ok in (("declared", present), ("complete", present and covered)):
            result[f"{reader}_{scope}"] = r["grade"] if ok else "interpretation_gap"
    return result


def panel_score(s) -> dict:
    """Contrast grading, independent behavioral agreement and prior model readings."""
    rows, originals = {}, Counter()
    matrix = Counter()
    labels = {f"{r}_{v}": Counter() for r in ("qwen", "independent") for v in VIEWS}
    common = Counter()
    flags = Counter()
    for k, v in s.panel.items():
        row = assignment(v, s.context[k])
        rows[k] = row
        row["original"] = v["primary"]
        old = s.earlier[k]
        row["before"] = old["selection"][PRIMARY]["decision"]
        scores = {}
        for slot, m in v["models"].items():
            item = behavior(s.behavior[k]["models"][slot])
            before = old["models"][slot]["cases"][PRIMARY]
            after = m["cases"][PRIMARY]
            common.update(common_checks(before, after))
            scores[slot] = item
            grade = m["cases"][PRIMARY]["grade"]
            if slot == v["primary"]:
                originals.update(item["tally"])
            outcome = (
                "agrees"
                if item["all_agree"]
                else "fails"
                if item["tally"].get("fails")
                else "differs"
                if item["tally"].get("differs")
                else "open"
            )
            matrix[grade + " / " + outcome] += 1
            reason = row["role"][slot]["scope"]
            if reason:
                flags[reason + " / " + grade] += 1
            earlier = s.labels[k].get(slot, {}).get("review")
            if earlier:
                for which, value in reading_grades(
                    before, after, not row["incomplete"]
                ).items():
                    labels[which][earlier["verdict"] + " / " + value] += 1
        row["behavior"] = scores
    return {
        "rows": rows,
        "totals": cross(list(rows.values())),
        "original_behavior": dict(originals),
        "behavior_by_grade": dict(matrix),
        "comparison": {m: dict(c) for m, c in labels.items()},
        "common": dict(common),
        "orientation": dict(flags),
    }


def controls_score(items: list[dict]) -> dict:
    records = {}
    for method in selection.MODES[1:]:
        tally = Counter()
        cells = Counter()
        for item in items:
            guess = item["methods"].get(method, {}).get("status", "inadmissible")
            answer = item["expected"]
            outcome = (
                "right"
                if guess == answer
                else "withheld"
                if guess in ("unresolved", "inadmissible")
                else "wrong"
            )
            tally[outcome] += 1
            cells[f"{answer} / {guess}"] += 1
        records[method] = {"tally": dict(tally), "pairs": dict(cells)}
    return records
