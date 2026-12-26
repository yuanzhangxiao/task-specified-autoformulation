"""Check the reference across the public and synthetic experiments.

Compare the loss of both sets of fitted opponents to one fixed reference.
No synthetic response enters the public performance calculation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean

from scripts.ordered_assessment.storage import export, read

from .selection import TIE


def preference(anchor: float, rival: float) -> str:
    """Report numerical ties explicitly. Differences are descriptive."""
    if min(anchor, rival) < 0 or not all(map(isfinite, (anchor, rival))):
        raise ValueError("Expected two finite losses")
    if abs(anchor - rival) <= TIE * max(1.0, anchor, rival):
        return "tie"
    return "reference" if anchor < rival else "opponent"


def verify_reference(fold: dict, design: dict) -> dict:
    """Compare fitted parameters and structural settings, not centered hashes."""
    tag = fold["arms"]["deletion"]["parent"]
    if not tag or tag != design["reference"]:
        raise ValueError("Changed reference identifier")
    active = fold["selected"][tag]
    match = design["forecasts"][tag]
    if (
        active["violates"]
        or match["fails"]
        or not match["deletion"]
        or active["error"] != match["fit_error"]
        or any(
            active[k] != match[k]
            for k in (
                "settings",
                "coefficients",
                "rates",
                "rank",
                "warnings",
                "omitted_warnings",
            )
        )
    ):
        raise ValueError("Changed reference law")
    return active


def comparison(case: dict, designs: list[dict], key: str) -> dict:
    """Retain both fold directions and distinguish joint from isolated comparisons."""
    clause = case["structure"]["requirements"].get(key)
    overlap = tuple(
        case["structure"]["arms"][a]["contrasts"][key]["status"]
        for a in ("deletion", "expanded")
    )
    if key == "entire":
        scope = "whole"
    elif overlap == ("isolated", "isolated"):
        scope = "both_isolated"
    elif overlap[1] == "isolated":
        scope = "newly_isolated"
    elif clause["implied_by"]:
        scope = "implied"
    else:
        scope = "coupled"
    if len(designs) != 2 or len(case["folds"]) != 2:
        raise ValueError("Expected two complementary folds")
    lhs, rhs = case["folds"]
    if lhs["omitted"] != rhs["fit"] or rhs["omitted"] != lhs["fit"]:
        raise ValueError("Mismatched events")
    rows = []
    for f, design in zip(case["folds"], designs, strict=True):
        base = verify_reference(f, design)
        row = {"reference": base["score"]}
        warn = bool(base["warnings"] or base["omitted_warnings"])
        deficient = base["rank"] < len(base["coefficients"])
        for arm in ("deletion", "expanded"):
            tag = f["arms"][arm]["against"][key]["rival"]
            if tag is None:
                return {"scope": scope, "status": "incomplete"}
            other = f["selected"][tag]
            if not other["violates"] or (
                key != "entire" and key not in other["violates"]
            ):
                raise ValueError("Opponent has the wrong structural label")
            warn |= bool(other["warnings"] or other["omitted_warnings"])
            deficient |= other["rank"] < len(other["coefficients"])
            row[arm] = other["score"]
            row[arm + "_difference"] = other["score"] - base["score"]
            row[arm + "_result"] = preference(base["score"], other["score"])
        rows.append({**row, "warnings": warn, "rank_deficient": deficient})
    avg = {k: mean(x[k] for x in rows) for k in ("reference", "deletion", "expanded")}
    before = preference(avg["reference"], avg["deletion"])
    after = preference(avg["reference"], avg["expanded"])
    return {
        "scope": scope,
        "status": "available",
        "folds": rows,
        "mean": avg,
        "before": before,
        "after": after,
        "rival_change": preference(avg["deletion"], avg["expanded"]),
        "eligible_to_compare": scope in {"both_isolated", "whole"},
    }


def paired(public: dict, stress: dict) -> dict:
    """Check the two experiment identifiers and summarize only comparable contrasts."""
    a, b = public["config"], stress["config"]
    if (
        a["name"] != "automatic_rivals_public_v1"
        or b["name"] != "automatic_rivals_fixed_reference_v1"
        or any(a[k] != b[k] for k in ("method", "smoke"))
        or public["tasks"].keys() != stress["designs"].keys()
    ):
        raise ValueError("Incompatible studies")
    results = {}
    summaries = {}
    for name, t in public["tasks"].items():
        partners = stress["designs"][name]
        results[name] = {}
        for key in (*t["structure"]["requirements"], "entire"):
            c = comparison(t, partners, key)
            results[name][key] = c
            totals = summaries.setdefault(c["scope"], Counter())
            totals["count"] += 1
            if c["status"] == "incomplete":
                totals["incomplete"] += 1
            elif c["eligible_to_compare"]:
                totals[c["before"] + "_to_" + c["after"]] += 1
                totals["rival_change_" + c["rival_change"]] += 1
                totals["warnings"] += any(x["warnings"] for x in c["folds"])
                totals["rank_deficient"] += any(x["rank_deficient"] for x in c["folds"])
    return {"totals": summaries, "tasks": results}


def run(data: Path, data_sha: str, designs: Path, design_sha: str, dest: Path) -> dict:
    report = paired(read(data, data_sha), read(designs, design_sha))
    digest = export(dest, {"data": data_sha, "design": design_sha, **report})
    return {"digest": digest, "totals": report["totals"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("data_sha")
    parser.add_argument("designs", type=Path)
    parser.add_argument("design_sha")
    parser.add_argument("dest", type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
