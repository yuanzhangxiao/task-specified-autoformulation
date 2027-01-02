"""Post-release comparisons. Pair repetitions and commands within a system."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from scripts.graph_completion import tally
from scripts.information_revision import comparison as c

from . import edits, fit, policy

PAIRS = (
    (policy.PRIMARY, policy.PRIOR),
    (policy.PRIMARY, fit.LOSSES[0]),
    (policy.PRIMARY, edits.FIXED),
    (fit.LOSSES[0], policy.PRIOR),
    (edits.FIXED, policy.PRIOR),
)


def _variation(left, right, families):
    """Use a family analysis only for repeated families."""
    if len(set(families.values())) < len(families):
        return c.sensitivity(left, right, families)
    names = sorted(left)
    result = c.counts([left[k] for k in names], [right[k] for k in names])
    result["omit_system"] = (
        {k: c.mean(left[v] - right[v] for v in names if v != k) for k in names}
        if len(names) > 1
        else {}
    )
    return result


def aggregate(batches: dict, families: dict, *, methods=policy.ARMS, contrasts=PAIRS):
    """Mean across batches, then repetitions, then systems. Never combine panels."""
    samples = defaultdict(list)
    delivered = defaultdict(list)
    repeats = set()
    for _, cases in sorted(batches.items()):
        if not families or cases.keys() != families.keys():
            raise ValueError("Different system roster")
        for system, arms in sorted(cases.items()):
            for name, values in sorted(arms.items()):
                arm, rep = name.split(".")
                if arm not in methods or set(values["events"]) != set(c.SLOTS):
                    raise ValueError("Wrong policy or event roster")
                samples[system, rep, arm].append(tally.flat(values))
                repeats.add(rep)
                delivered[arm].extend(values["events"].values())
    if not repeats or any(
        len(samples[system, r, a]) != len(batches)
        for system in families
        for r in repeats
        for a in methods
    ):
        raise ValueError("Incomplete assignments")
    assignments = {
        k: {t: c.mean(x[t] for x in g) for t in tally.METRICS}
        for k, g in sorted(samples.items())
    }
    summary = {"arm": {}, "comparisons": {}, "systems": {}, "families": families}
    for arm in methods:
        raw = delivered[arm]
        block = {
            s: {
                t: c.mean(assignments[s, r, arm][t] for r in sorted(repeats))
                for t in tally.METRICS
            }
            for s in sorted(families)
        }
        summary["systems"][arm] = block
        summary["arm"][arm] = {
            t: c.mean(row[t] for row in block.values()) for t in tally.METRICS
        } | {
            "median": median(row["nmse"] for row in block.values()),
            "route": dict(Counter(x["route"] for x in raw)),
            "supported": sum(x["supported"] for x in raw),
            "n_events": len(raw),
        }
    for lhs, rhs in contrasts:
        diff = tally.paired(batches, assignments, lhs, rhs)
        for t in c.METRICS:
            diff[t] = _variation(
                *[
                    {k: row[t] for k, row in summary["systems"][a].items()}
                    for a in (lhs, rhs)
                ],
                families,
            )
        summary["comparisons"][lhs + "-" + rhs] = diff
    return summary


def shape_changes(features: list[dict], *, methods=policy.ARMS, contrasts=PAIRS):
    """Count present and missing peaks first. Compare timing only for visible peaks."""
    lookup = defaultdict(dict)
    for row in features:
        key = tuple(row[t] for t in ("batch", "job", "axis", "pair", "target"))
        a = row["arm"]
        if a in lookup[key]:
            raise ValueError("Duplicate feature")
        lookup[key][a] = row
    if not lookup or any(
        set(arms) != set(methods)
        or len(
            {
                (
                    v["observed_peak"],
                    v["observed_time"],
                    v["observed"],
                    v["near"],
                    v["radius"],
                )
                for v in arms.values()
            }
        )
        != 1
        for arms in lookup.values()
    ):
        raise ValueError("Unpaired feature")
    summary = {}
    for label, level in (("levels", True), ("contrasts", False)):
        items = [v for k, v in sorted(lookup.items()) if (k[2] == "level") == level]
        report = {"arm": {}, "comparisons": {}}
        for a in methods:
            vals = [v[a] for v in items]
            visible = [r for r in vals if r["absolute_steps"] is not None]
            report["arm"][a] = {
                "cells": len(vals),
                "direction": dict(Counter(r["label"] for r in vals)),
                "visible": len(visible),
                "sign_own": sum(r["winning_sign"] for r in visible),
                "steps": c.mean(r["absolute_steps"] for r in visible)
                if visible
                else None,
                "magnitude_sd": c.mean(r["magnitude_sd"] for r in vals)
                if vals
                else None,
                "half_swaps": sum(r["flip"] for r in visible),
                "clear_swaps": sum(r["clear_flip"] for r in visible),
                "near_observed": sum(r["near"] and r["observed"] for r in vals),
            }
        for lhs, rhs in contrasts:
            pairs = [(g[lhs], g[rhs]) for g in items]
            both = [
                (a, b)
                for a, b in pairs
                if a["absolute_steps"] is not None and b["absolute_steps"] is not None
            ]
            changes = {
                k: c.counts([a[k] for a, b in group], [b[k] for a, b in group])
                if group
                else None
                for k, group in (
                    ("magnitude_sd", pairs),
                    ("absolute_steps", both),
                    ("relative_time", both),
                )
            }
            for k in (
                "label",
                "winning_sign",
                "flip",
                "clear_flip",
                "primary",
                "one_service",
            ):
                changes[k] = dict(
                    Counter(f"{b[k]}->{a[k]}" for a, b in pairs if a[k] != b[k])
                )
            report["comparisons"][lhs + "-" + rhs] = changes
        summary[label] = report
    return summary
