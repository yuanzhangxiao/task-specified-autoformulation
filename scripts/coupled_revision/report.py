"""Build a browser for coupled training trajectories and revision decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

from autoformalism.rebuttal.prefit_replay import sealed_read

from . import audit, channel, equations, features, package, records, results

VIEW = Path(__file__).with_name("viewer.html")
ARMS = results.ARMS


def safe_json(payload):
    return (
        json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        .replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )


def comparisons(row, responses):
    groups = [results.report(row, k)["contrasts"]["pairs"] for k in ARMS]
    pairs = []
    for values, probe in zip(zip(*groups, strict=True), responses, strict=True):
        fields = (
            "on",
            "off",
            "start",
            "target",
            "driver",
            "mandatory",
            "observed",
            "peak_time",
            "rms",
            "changed_auxiliaries",
        )
        first = {k: values[0][k] for k in fields}
        if any(first != {k: v[k] for k in fields} for v in values[1:]):
            raise ValueError("Misaligned intervention reports")
        if any(probe[k] != first[k] for k in first.keys() & probe.keys()):
            raise ValueError("Misaligned sensitivity analysis")
        pairs.append(
            first
            | {
                "route": probe["path"],
                "sensitivity": probe["by_arm"],
                "by_arm": {
                    k: {f: x[f] for f in ("predicted", "rmse", "adequate", "direction")}
                    for k, x in zip(ARMS, values, strict=True)
                },
            }
        )
    return pairs


def _points(row):
    """Keep observed times and a single copy of bit-identical predictions."""
    return [
        {
            "id": c["id"],
            "time": c["time"],
            "observed": c["observed"],
            "forecast": {
                k: c["forecast"][k]
                for k in ARMS
                if not any(
                    c["forecast"][k] == c["forecast"][earlier]
                    for earlier in ARMS[: ARMS.index(k)]
                )
            },
            "as": {
                k: next(z for z in ARMS if c["forecast"][z] == c["forecast"][k])
                for k in ARMS
            },
        }
        for c in row["curves"]
    ]


def _detail(row, k):
    choice = results.choices(row)[k]
    r = choice["review"]["report"]
    steps = []
    for s in choice.get("slots", []):
        steps.append(
            {
                "attempt": s["slot"] + 1,
                "objective": s["mode"],
                "term": s["term"],
                "calls": s["calls"],
                "proposed": len(s["audits"]),
                "accepted": sum(not a["violations"] for a in s["audits"]),
                "issues": sorted({v for a in s["audits"] for v in a["violations"]}),
                "promoted": any(
                    a["id"] == x["winner"]
                    for a in s["audits"]
                    for x in row["promotions"][k]
                ),
            }
        )
    return {
        "point": choice["model"]["point"],
        "steps": steps,
        "terms": package.terms(row, k),
        "events": r["events"],
        "extrema": r["landmarks"],
        "repeated": r["repeated"],
        "min": r["minimum"],
        "worst": r["worst"],
        "structural": choice["review"]["structural"],
    }


def detail(row, i, stats, probes):
    name = row["case"]
    record = row["record"]
    fields = (
        "equations",
        "initials",
        "limitations",
        "parameters",
        "domains",
        "method",
        "layout",
    )
    return {
        "tag": f"v{i:02d}",
        "name": name,
        "summary": stats["variants"][name],
        "terms": {arm: _detail(row, arm) for arm in ARMS},
        "levels": row["levels"],
        "equations": equations.packet(row),
        "ports": row["ports"],
        "targets": row["targets"],
        "scales": row["scales"],
        "coefficients": package.parameters(row),
        "parent": {k: record[k] for k in fields},
        "events": _points(row),
        "pairs": comparisons(row, probes["cases"][name]["pairs"]),
        "checks": row["checks"],
        "mechanisms": row["parent"]["mechanisms"],
        "grid": row["parent"]["grid"],
        "effort": stats["effort"]["scores"][name],
        "provider": row["provider"],
        "activation": row["screens"]["final"]["activation"],
        "offers": [
            o
            for o in row["screens"]["final"]["operations"] or []
            if o["source"] == "20b"
        ],
    }


def examples(cases):
    """Navigate to the largest improvements, misses and competing hypotheses."""

    def score(c, arm):
        return c["summary"]["scores"][arm]

    def gain(c):
        return score(c, "A") - score(c, "B")

    def target_and_event(c, mode):
        a, b = c["terms"]["A"]["events"], c["terms"]["B"]["events"]

        def rank(id_):
            return fmean(a[id_].values()) - fmean(b[id_].values())

        event = mode(a, key=rank)
        target = mode(a[event], key=lambda k: a[event][k] - b[event][k])
        return {"case": c["tag"], "event": event, "target": target}

    options = [
        {
            "label": "Largest mean improvement",
            **target_and_event(max(cases, key=gain), max),
        }
    ]
    llm = [
        c for c in cases if any(v["source"] == "20b" for v in c["terms"]["C"]["terms"])
    ]
    if llm:
        c = max(llm, key=lambda x: abs(score(x, "B") - score(x, "C")))
        selected = max(
            c["events"],
            key=lambda e: abs(
                fmean(c["terms"]["C"]["events"][e["id"]].values())
                - fmean(c["terms"]["B"]["events"][e["id"]].values())
            ),
        )
        options.append(
            {
                "label": "Retained 20B operation",
                "case": c["tag"],
                "event": selected["id"],
                "target": max(
                    c["targets"],
                    key=lambda t: abs(
                        c["terms"]["C"]["events"][selected["id"]][t]
                        - c["terms"]["B"]["events"][selected["id"]][t]
                    ),
                ),
            }
        )
    pairs = [
        (c, i, p)
        for c in cases
        for i, p in enumerate(c["pairs"])
        if p["rms"] > 0 and p["mandatory"]
    ]
    for ok, title in (
        (False, "Missed rare response"),
        (True, "Preserved rare response"),
    ):
        group = [z for z in pairs if z[2]["by_arm"]["B"]["adequate"] == ok]
        if group:
            q, j, a = (min if ok else max)(
                group, key=lambda z: z[2]["by_arm"]["B"]["rmse"] / z[2]["rms"]
            )
            options.append(
                {
                    "label": title,
                    "case": q["tag"],
                    "event": a["on"],
                    "target": a["target"],
                    "pair": j,
                }
            )
    change = [
        (c, j, p)
        for c in cases
        for j, p in enumerate(c["pairs"])
        if p["by_arm"]["A"]["adequate"] and not p["by_arm"]["B"]["adequate"]
    ]
    if change:
        q, j, a = change[0]
        options.append(
            {
                "label": "Refit alone passed",
                "case": q["tag"],
                "event": a["on"],
                "target": a["target"],
                "pair": j,
            }
        )
    improved = [
        c
        for c in cases
        if results.compare(score(c, "A"), score(c, "B"))["practical"] == "lower"
    ]
    if improved:
        best = max(improved, key=lambda c: gain(c) / score(c, "A"))
        options.append(
            {"label": "Largest relative gain", **target_and_event(best, max)}
        )

    def worst(c):
        a, b = c["terms"]["A"]["events"], c["terms"]["B"]["events"]
        return min(fmean(a[i].values()) - fmean(b[i].values()) for i in a)

    regressed = min(cases, key=worst)
    if worst(regressed) < 0:
        options.append(
            {"label": "Largest event loss", **target_and_event(regressed, min)}
        )
    return options


def render(root):
    table = list(audit.load(root / "audit"))
    summary = sealed_read(root / "summary.json")
    records.same(
        summary["audit"],
        sealed_read(root / "audit/results.json")["artifact_sha256"],
        "Different audit",
    )
    probes = channel.read(root, summary["audit"])
    cases = [detail(r, i, summary, probes) for i, r in enumerate(table)]
    assessment = features.measurements(table)
    data = {
        "cases": cases,
        "coordinateKey": equations.KEY,
        "examples": examples(cases) + features.smallest_retained_drop(assessment),
        "shapes": features.aggregate(assessment),
        "summary": {k: v for k, v in summary.items() if k != "variants"},
    }
    html = VIEW.read_text()
    if html.count("__EVIDENCE__") != 1:
        raise ValueError("Invalid report template")
    page = html.replace("__EVIDENCE__", safe_json(data))
    dest = root / "REPORT.html"
    (root / "EQUATIONS.txt").write_text(equations.catalog(cases))
    (root / "features.csv").write_text(package._csv(assessment))
    dest.write_text(page)
    return {"report": str(dest), "cases": len(cases), "views": len(data["examples"])}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(render(cli.parse_args().root), indent=2))
