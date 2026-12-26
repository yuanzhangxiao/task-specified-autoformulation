"""Explain policy transitions on the old locked assignments without new fits."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import fmean

from scripts.formal_evaluation import identity as ids

from . import diagnostics, training

HISTORY = "224b18a219db6f49f56c50e0206495e48d86ff11f27469df917d36c5e5deb015"


def compare(src: training.Sources):
    source = ids.read(src.selection / "scores.json", HISTORY)
    selected = ids.read(src.selection / "selected/manifest.json", training.PRIOR)
    decisions = []
    shifts = []
    for system, row in sorted(source["systems"].items()):
        for assignment in ("A", "B", "full"):
            key = f"{row['code']}/{assignment}"
            record = ids.read(
                src.selection / "selected" / key / "selection.json",
                selected["tasks"][key],
            )
            scores = row[assignment]
            trace = ids.read(
                src.selection / "scores" / key / "events.json", scores["detail"]
            )
            if trace["decision"] != record[ids.DIGEST] or trace["key"] != key:
                raise ValueError("Mismatched prior assignment")
            for name in ("F", "D", "H"):
                before, after = (
                    scores[f"{rule}/{name}"] for rule in ("original", "protected")
                )
                transition = (before["checks_complete"], after["checks_complete"])
                changed = before["selection"] != after["selection"]
                has_pass = bool(
                    record["portfolios"][name]["supported"]
                    and not (
                        record["reading"]["missing"] or record["reading"]["uncovered"]
                    )
                )
                if changed != after["changed"] or has_pass != transition[1]:
                    raise ValueError("Unexpected previous selector behavior")
                decisions.append(
                    {
                        "system": system,
                        "arm": name,
                        "fit": assignment,
                        "earlier": before["selection"],
                        "protected": after["selection"],
                        "before_grade": before["checks"],
                        "after_grade": after["checks"],
                        "before_pass": transition[0],
                        "after_pass": transition[1],
                        "passing_fit_available": has_pass,
                        "switched": changed,
                        "scored_on": "omitted"
                        if assignment != "full"
                        else "reconstruction",
                        "n_events": before["n"],
                        "before_nmse": before["nmse"],
                        "after_nmse": after["nmse"],
                        "increase": after["nmse"] - before["nmse"],
                    }
                )
                if name == "H" and assignment != "full":
                    for r in trace["events"]:
                        a, b = (
                            r["scores"][k + "/H"] for k in ("original", "protected")
                        )
                        if not changed and a != b:
                            raise ValueError("Same choice issued different forecasts")
                        shifts.append(
                            (
                                system,
                                r["event"],
                                changed,
                                has_pass,
                                a["nmse"],
                                b["nmse"],
                            )
                        )
    return decisions, explain(decisions, shifts)


def explain(decisions: list[dict], shifts: list[tuple]):
    """Attribute the change only on an identical, fully paired event roster."""
    counts = Counter(
        (r["before_pass"], r["after_pass"], r["switched"]) for r in decisions
    )
    if not shifts or len({(r[0], r[1]) for r in shifts}) != len(shifts):
        raise ValueError("Missing or duplicated events")
    before = fmean(r[4] for r in shifts)
    after = fmean(r[5] for r in shifts)
    changed = [r for r in shifts if r[2] and not r[3]]
    paired = sum(r[5] - r[4] for r in changed) / len(shifts)
    diagnostics.close(after - before, paired)
    return {
        "decisions": len(decisions),
        "both_supported": counts[True, True, False] + counts[True, True, True],
        "improved_support": counts[False, True, True],
        "lost_support": counts[True, False, True],
        "switched_incomplete": counts[False, False, True],
        "unchanged_incomplete": counts[False, False, False],
        "switched_total": sum(r["switched"] for r in decisions),
        "hybrid_assignments": sum(
            r["scored_on"] == "omitted" and r["arm"] == "H" for r in decisions
        ),
        "hybrid_before": before,
        "hybrid_after": after,
        "events": len(shifts),
        "affected_events": len(changed),
        "attributed_increase": paired,
    }


def partition(decisions: list[dict], summary: dict) -> list[dict]:
    """Weight earlier policy changes by the number of paired forecast requests."""
    buckets = defaultdict(list)
    seen = set()
    for d in decisions:
        if d["scored_on"] != "omitted" or d["arm"] != "H":
            continue
        key = d["system"], d["fit"]
        if key in seen or d["n_events"] < 1:
            raise ValueError("Bad previous assignment")
        seen.add(key)
        buckets[d["before_pass"], d["after_pass"], d["switched"]].append(d)
    rows = []
    for (before, after, switch), entries in sorted(buckets.items(), reverse=True):
        count = sum(d["n_events"] for d in entries)
        row = {
            "before_pass": before,
            "after_pass": after,
            "switched": switch,
            "fits": len(entries),
            "events": count,
            "assignments": ", ".join(f"{d['system']} {d['fit']}" for d in entries),
        }
        for field in ("before_nmse", "after_nmse"):
            row[field] = fmean(
                [d[field] for d in entries], weights=[d["n_events"] for d in entries]
            )
        rows.append(row)
    n = sum(r["events"] for r in rows)
    if not n or n != summary["events"] or len(seen) != summary["hybrid_assignments"]:
        raise ValueError("Incomplete previous assignment")
    for label in ("before", "after"):
        overall = sum(r["events"] * r[label + "_nmse"] for r in rows) / n
        diagnostics.close(summary["hybrid_" + label], overall)
    return rows
