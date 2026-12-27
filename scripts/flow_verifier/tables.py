"""Tabulate scientific decisions, recording conditional denominators explicitly."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from statistics import fmean, median

from . import corpus


def packed(x) -> str:
    return json.dumps(
        x, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    )


def name(label: dict | None) -> str | None:
    return label["key"] if label else None


def compare(pool: dict, version="selection", level="complete") -> dict:
    """Report a forced scientific substitution separately from the forecast."""
    d = pool[version][level]
    alt = d["scientific_first"]
    x = d["primary"]
    lead = alt["choice"]
    if (alt["status"] == "supported") != bool(d["scientific"]):
        raise ValueError("Inconsistent endorsement")
    return {
        "decision": d["decision"],
        "forecast": name(x),
        "forecast_nmse": x["loss"],
        "forecast_grade": x["grade"],
        "forecast_endorsed": x["supported"],
        "reference": name(d["reference"]),
        "supported": len(d["supported"]),
        "endorsement": name(d["scientific"]),
        "lead": name(lead),
        "lead_grade": alt["status"],
        "lead_open": alt["min_unresolved"] if lead else None,
        "lead_nmse": lead["loss"] if lead else None,
        "lead_differs": name(x) != name(lead) if lead else None,
        "lead_minus_forecast": lead["loss"] - x["loss"] if lead else None,
    }


def describe(pool: dict) -> dict:
    """Every comparison uses the actual enrolled selection slots."""
    selectable = [m for m in pool["models"].values() if m["eligible"]]
    row = compare(pool)
    partial = compare(pool, level="declared")
    counts = Counter(m["grade"] for m in selectable)
    if (
        len(selectable) != len(pool["selection"]["complete"]["qualified"])
        or partial["supported"] != counts["supported"]
    ):
        raise ValueError("Unpaired model counts")
    if row["supported"] != (counts["supported"] if pool["complete"] else 0):
        raise ValueError("An unexpressed statement was lost")
    return {
        "admitted": len(pool["models"]),
        "selectable": len(selectable),
        "covered": pool["complete"],
        "old_covered": pool["old_complete"],
        "passed": counts["supported"],
        "open": counts["unresolved"],
        "contradicted": counts["conflicting"] + counts["bypass"],
        "executable_choice": partial["endorsement"],
        "executable_decision": partial["decision"],
        **row,
        "prior_forecast": compare(pool, "previous")["forecast"],
        "prior_lead_grade": compare(pool, "previous")["lead_grade"],
        "prior_endorsement": compare(pool, "previous")["endorsement"],
        "conjunction_lead_grade": compare(pool, "both")["lead_grade"],
    }


def label(s: corpus.Inputs, key: str, pool: dict) -> dict:
    p = s.source.design[pool["token"]]
    names = {
        s.source.design[c["token"]]["system"]: s.source.names[k]
        for k, c in s.source.curves.items()
    }
    fields = (
        "system",
        "name",
        "law",
        "naming",
        "tier",
        "percent",
        "stride",
        "replicate",
    )
    return {
        "pool": key,
        "panel": pool["panel"],
        "task": pool["code"],
        "title": names[p["system"]],
        **{f: p[f] for f in fields},
    }


def counts(rows, field) -> dict:
    return dict(sorted(Counter(row[field] for row in rows).items()))


def comparison_summary(rows: list[dict]) -> dict:
    """On which common pools would a compulsory scientific lead change NMSE?"""
    matched = [r for r in rows if r["lead"]]
    changed = [r for r in matched if r["lead_differs"]]
    shared = [r for r in rows if r["endorsement"]]

    def costs(group):
        return {
            "count": len(group),
            **{
                k: fmean(r[k] for r in group) if group else None
                for k in ("forecast_nmse", "lead_nmse", "lead_minus_forecast")
            },
        }

    return {
        "pools": len(rows),
        "admitted": sum(r["admitted"] for r in rows),
        "selectable": sum(r["selectable"] for r in rows),
        "coverage": sum(r["covered"] for r in rows),
        "prior_coverage": sum(r["old_covered"] for r in rows),
        "executable": counts(rows, "executable_decision"),
        "lead": counts(rows, "lead_grade"),
        "prior": counts(rows, "prior_lead_grade"),
        "conjunction": counts(rows, "conjunction_lead_grade"),
        "forecast": counts(rows, "decision"),
        "grade": counts(rows, "forecast_grade"),
        "prior_forecast_changes": sum(
            r["forecast"] != r["prior_forecast"] for r in rows
        ),
        "vs_reference": sum(r["forecast"] != r["reference"] for r in rows),
        "both_endorsed": len(shared),
        "matching_endorsements": sum(r["endorsement"] == r["lead"] for r in shared),
        "matched": costs(matched),
        "replacements": costs(changed),
        "replacement_grades": counts(changed, "lead_grade"),
    }


def summary(conditions: list[dict]) -> dict:
    return {
        panel: comparison_summary([r for r in conditions if r["panel"] == panel])
        for panel in corpus.PANELS
    }


def model_row(m: dict, covered: bool) -> dict:
    """Do not mix an unimplemented statement with a failed test of an equation."""
    return {
        "selectable": m["eligible"],
        "training_nmse": m["loss"],
        "prior_grade": m["previous"],
        "rate_test": m["initial"],
        "before_process_audit": m["before_audit"],
        "grade": m["grade"],
        "all_claims_supported": bool(covered and m["grade"] == "supported"),
        "old_and_new": m["both"],
        "conflicts": m["penalties"][0],
        "unresolved": m["penalties"][1],
        "cost": packed(m["cost"]),
    }


def measured(summary: dict, models: dict):
    """Yield single-event features and errors only for measured output knots."""
    out = []
    for key in dict.fromkeys(
        (summary["forecast"], summary["lead"], summary["endorsement"])
    ):
        if key is None:
            continue
        groups = defaultdict(list)
        for item in models[key]["features"]:
            groups[item["target"]].append(item)
        for y, features in groups.items():
            row = {
                "candidate": key,
                "forecast": key == summary["forecast"],
                "lead": key == summary["lead"],
                "target": y,
                "events": len(features),
            }
            for field in ("peak_relative", "time_relative", "recovery_error"):
                v = [f[field] for f in features if f[field] is not None]
                row["measured_" + field] = len(v)
                row["median_" + field] = median(v) if v else None
            out.append(row)
    return out


def evidence_row(c: dict) -> dict:
    details = c.get("evidence", {})
    return {
        **{
            k: c.get(k)
            for k in (
                "citation",
                "kind",
                "source",
                "target",
                "actor",
                "role",
                "status",
                "basis",
            )
        },
        "driver_exclusive": details.get("whole_input"),
        "membership": packed(details.get("entries", [])),
        "from_zero": packed(details.get("domain_certificate", {}).get("from_zero", [])),
        "matched": details.get("matched"),
        "reproduced": details.get("reproduced"),
        "witness": packed(details.get("witness")),
        "proof": packed(
            {k: v for k, v in details.items() if k not in {"attribution", "numerics"}}
        ),
    }


def step_rows(c: dict):
    e = c.get("evidence", {})
    for who, steps in e.get("attribution", {}).items():
        for index, w in enumerate(steps):
            yield {
                "index": index,
                "actor": who,
                **w,
                "fitted": e["fitted"][index],
                "observed": e["expected"][index],
                "solver_check": packed(e["numerics"][index]),
            }


def produce(inputs: corpus.Inputs, pools: dict, interface: dict) -> dict[str, list]:
    sheets = defaultdict(list)
    seen = set()
    for key, p in sorted(pools.items()):
        meta = label(inputs, key, p)
        summary = describe(p)
        sheets["decisions"].append(meta | summary)
        short = {f: meta[f] for f in ("pool", "panel", "system", "name")}
        for v in ("selection", "previous", "both"):
            for k in ("complete", "declared"):
                sheets["selectors"].append(
                    short | {"version": v, "coverage": k} | compare(p, v, k)
                )
        sheets["event_summary"].extend(
            short | a for a in measured(summary, p["models"])
        )
        if p["code"] not in seen:
            seen.add(p["code"])
            for ref, line in inputs.jobs[key].spec.items():
                sheets["public_statements"].append(
                    {
                        "task": p["code"],
                        "system": meta["system"],
                        "citation": ref,
                        "covers_whole_task": p["complete"],
                        "words": line["quote"],
                        "tests": packed(line["claims"]),
                        "size": line["size"],
                        "remaining": packed(line["remaining"]),
                        "explanation": line["explanation"],
                        "channels": packed(inputs.source.specs[p["code"]]["aliases"]),
                    }
                )
        for name, m in sorted(p["models"].items()):
            identity = short | {"candidate": name}
            extra = interface[key].get(name, {})
            sheets["candidates"].append(
                identity
                | model_row(m, p["complete"])
                | {
                    "forecast": name == summary["forecast"],
                    "lead": name == summary["lead"],
                    "endorsement": name == summary["endorsement"],
                    "fresh": extra.get("same"),
                }
            )
            for c in m["checks"] + m["optional"]:
                sheets["evidence"].append(identity | evidence_row(c))
                sheets["attributions"].extend(identity | v for v in step_rows(c))
            sheets["events"].extend(identity | f for f in m["features"])
            for observed, predicted in zip(
                p["observations"], m["returns"], strict=True
            ):
                for mode in ("raw", "adjusted"):
                    row = {
                        f: observed[f]
                        for f in (
                            "target",
                            "source",
                            "on",
                            "off",
                            "base",
                            "end",
                            "established",
                        )
                    }
                    row["view"] = mode
                    for tag, item in [("measured", observed), ("fitted", predicted)]:
                        for field, x in item[mode].items():
                            row[tag + "_" + field] = (
                                packed(x) if isinstance(x, list) else x
                            )
                    sheets["responses"].append(identity | row)
    return dict(sheets)
