"""Describe response coverage and error on paired measurements for optional leads."""

from __future__ import annotations

import base64
import gzip
import json
from collections import Counter
from statistics import fmean, median

from scripts.independent_verifier import figures
from scripts.process_evidence import review

from . import tables


def choice(label):
    return label["key"] if label else None


def add_curves(inputs, slots, series):
    """Attach only the alternatives that were absent from the original viewer."""
    for key, name in slots.items():
        if not name:
            continue
        j = inputs.jobs[key]
        data = json.loads(gzip.decompress(base64.b64decode(series[key])))
        if name in data["predicted"]:
            continue
        if j.curves:
            raise ValueError("Missing archived curve")
        t, _, _ = j.public(inputs.source.root)
        data["predicted"][name] = figures.packed(figures.fitted(t, j.fits[name]))
        data["equations"][name] = review.render(t.brief, t.data.info, j.fits[name])
        series[key] = figures.payload(data)


def comparisons(item: dict, record: dict) -> dict:
    """Report the new presentation filter relative to the signed decision slate."""
    old = choice(record["previous"])
    new = choice(record["choice"])
    if old != item["lead"]:
        raise ValueError("Mismatched initial lead")
    if record["status"] == "withheld":
        change = "withheld"
    elif old != new:
        change = "replaced"
    elif new:
        change = "retained"
    else:
        change = "no_lead"
    if change in {"replaced", "withheld"} and item["lead_grade"] != "provisional":
        raise ValueError("An endorsement was altered")
    values = {
        "after_filter": record["status"],
        "new_lead": new,
        "presentation": change,
        "new_lead_nmse": record["choice"]["loss"] if new else None,
        "eligible_before": record["feasible_before"],
        "eligible_after": record["feasible_after"],
    }
    for stage, slot in [("prior", old), ("replacement", new)]:
        effects = record["all_observations"][slot]["responses"] if slot else []
        for field in ("informative", "uncertain", "reproduced", "opposite", "unclear"):
            values[stage + "_" + field] = (
                sum(x[field] for x in effects) if effects else None
            )
    return values


def response_error(ground, fit) -> dict:
    """Measure excursion size on the same schedule as return direction."""
    peak = ground["peak"]
    if peak <= 0:
        raise ValueError("An informative step must have a nonzero excursion")
    return {
        "observed_peak": peak,
        "fitted_peak": fit["peak"],
        "peak_ratio": fit["peak"] / peak,
        "observed_fraction": ground["fraction"],
        "fitted_fraction": fit["fraction"],
        "fraction_error": abs(fit["fraction"] - ground["fraction"])
        if fit["fraction"] is not None
        else None,
    }


def per_step(pool: dict, entry: dict, record: dict):
    """Paired within-condition measurements. Keep every unresolved measurement out."""
    slots = {"prior": entry["lead"], "replacement": entry["new_lead"]}
    if not slots["prior"] or entry["prior_informative"] is None:
        return
    tests = {}
    for stage, name in slots.items():
        if not name:
            continue
        by_key = {}
        for c in record["all_observations"][name]["responses"]:
            k = c["driver"], c["output"]
            if k in by_key and by_key[k] != c:
                raise ValueError("Conflicting duplicate response")
            by_key[k] = c
        tests[stage] = by_key
    index = Counter()
    for i, step in enumerate(pool["observations"]):
        pair = step["source"], step["target"]
        ix = index[pair]
        index[pair] += 1
        if not step["established"] or pair not in tests["prior"]:
            continue
        row = {
            "on": step["on"],
            "off": step["off"],
            "source": pair[0],
            "target": pair[1],
        }
        for stage, name in slots.items():
            if not name:
                continue
            matched = pool["models"][name]["returns"][i]
            if any(
                matched[f] != step[f]
                for f in ("on", "off", "source", "target", "base", "end")
            ):
                raise ValueError("Wrong return")
            row[stage + "_reproduced"] = ix not in tests[stage][pair]["failed_steps"]
            for view in ("raw", "adjusted"):
                err = response_error(step[view], matched[view])
                row.update({stage + "_" + view + "_" + k: v for k, v in err.items()})
        yield row


def summarize(comparison, steps):
    revised = [r for r in comparison if r["presentation"] == "replaced"]
    paired = [r for r in steps if r["presentation"] == "replaced"]
    out = {
        "status": tables.counts(comparison, "after_filter"),
        "changes": tables.counts(comparison, "presentation"),
        "prior_informative": len(steps),
        "prior_reproduced": sum(r["prior_reproduced"] for r in steps),
        "paired_steps": len(paired),
    }
    if paired:
        for stage, col in [("prior", "lead_nmse"), ("replacement", "new_lead_nmse")]:
            out[stage] = {
                "mean_nmse": fmean(r[col] for r in revised),
                "matched": sum(r[stage + "_reproduced"] for r in paired),
            }
            for view in ("raw", "adjusted"):
                field = stage + "_" + view + "_"
                out[stage][view + "_median_peak_ratio"] = median(
                    r[field + "peak_ratio"] for r in paired
                )
                err = [
                    r[field + "fraction_error"]
                    for r in paired
                    if r[field + "fraction_error"] is not None
                ]
                out[stage][view + "_defined"] = len(err)
                out[stage][view + "_mean_absolute_fraction_error"] = (
                    fmean(err) if err else None
                )
    return out


def attach(pools, decisions, sheets):
    events = []
    diagnostics = []
    for row in sheets["decisions"]:
        meta = {k: row[k] for k in ("pool", "panel", "name", "system")}
        key = row["pool"]
        r = decisions[key]
        row.update(comparisons(row, r))
        labels = {k: row[k] for k in ("presentation", "lead", "new_lead")}
        events.extend(meta | labels | x for x in per_step(pools[key], row, r))
        for name, hits in r["all_observations"].items():
            for x in hits["responses"]:
                diagnostics.append(
                    meta
                    | {"candidate": name}
                    | x
                    | {"failed_steps": tables.packed(x["failed_steps"])}
                )
    sheets["observable_steps"] = events
    sheets["observable_candidates"] = diagnostics
    return {
        panel: summarize(
            [r for r in sheets["decisions"] if r["panel"] == panel],
            [r for r in events if r["panel"] == panel],
        )
        for panel in sorted({r["panel"] for r in sheets["decisions"]})
    }
