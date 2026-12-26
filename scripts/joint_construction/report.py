"""Build an offline report from committed scores and the separate equation audit."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import diagnostics, history, panel, training


def encode(obj) -> str:
    """Strict JSON and HTML-safe embedding of arbitrary labels and scientific prose."""
    return (
        json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def mechanism(row: dict):
    """A small text summary. Preserve the distinction between types of evidence."""
    values = {
        k: row[k]
        for k in ("kind", "source", "target", "status", "citation", "quote", "veto")
    }
    if "episodes" in row:
        useful = [e for e in row["episodes"] if e["informative"]]
        values["episodes"] = [sum(e["returns"] for e in useful), len(useful)]
    if "observed" in row:
        values["observed"] = row["observed"]
    if "witnesses" in row:
        values["shared"] = len(row["witnesses"])
    return values


def grade_join(p: dict, equations: dict, audit: dict) -> dict:
    key = p["key"]
    models = equations["tasks"][key]["equations"]
    findings = audit["tasks"][key]
    needed = {v["key"] for v in p["choices"].values()} - {"numerical_only"}
    if needed != set(models) or needed != set(findings):
        raise ValueError("Incomplete independent review")
    details = {}
    for slot in sorted(needed):
        entry = findings[slot]
        if entry["key"] != key or entry["slot"] != slot:
            raise ValueError("Wrong independent equation")
        full = p["models"][slot]
        public = {
            k: entry[k]
            for k in ("joint", "reason", "requirements", "weak_effect", "mode")
        }
        record = p["records"].get(slot)
        if record and (
            record["option"]["model"] != models[slot]["model"]
            or record["result"]["theta"] != models[slot]["theta"]
        ):
            raise ValueError("Independent equation has changed")
        details[slot] = {
            "public": public,
            "automatic": [mechanism(g) for g in full["findings"]],
            "equations": models[slot]["render"],
            "origin": record["option"]["origin"] if record else "parent",
            "label": record["option"]["label"] if record else "shared incumbent",
        }
    return details


def traces(qs, answers, predictions):
    """Store one copy of each issued equation curve, even when policies agree."""
    truth = {r["slot"]: r for r in answers["answers"]}
    slots = [q["slot"] for q in qs["batch"]]
    if (
        len(truth) != len(answers["answers"])
        or len(set(slots)) != len(slots)
        or not set(slots) == truth.keys() == predictions.keys()
    ):
        raise ValueError("Missing or duplicated curve identifiers")
    shown = []
    for q in qs["batch"]:
        k = q["slot"]
        series = {}
        for result in predictions[k]["forecasts"].values():
            c = result["curve"]["targets"]
            name = result["selected"]
            if name in series and series[name] != c:
                raise ValueError("Different curves from the same equation")
            series[name] = c
        schedule = q["schedule"]
        shown.append(
            {
                "name": truth[k]["event"],
                "clock": schedule["time"],
                "inputs": schedule["inputs"],
                "measurements": truth[k]["targets"],
                "models": series,
            }
        )
    return sorted(shown, key=lambda v: v["name"])


def stages(rows):
    out = {}
    for arm in ("H", "J"):
        data = [x for x in rows if x["arm"] == arm]
        models = {(x["system"], x["structure"]) for x in data}
        out[arm] = {
            "fits": len(data),
            "models": len(models),
            "candidate": sum(
                not x["missing"] and not x["exact_match_excluded"] for x in data
            ),
            "excluded": sum(x["exact_match_excluded"] for x in data),
            "eligible": sum(x["first_grade"] != "ineligible" for x in data),
            "pass": sum(x["first_grade"] == "supported" for x in data),
            "pass_with_recovery": sum(x["retained_pass"] for x in data),
            "eligible_with_recovery": sum(
                x["returned_grade"] != "ineligible" for x in data
            ),
            "lost_at_endpoint": sum(
                x["first_grade"] == "supported" and x["returned_grade"] != "supported"
                for x in data
            ),
            "fit_work": sum(x["first_evaluations"] for x in data),
            "extra_work": sum(x["additional_evaluations"] for x in data),
        }
    return out


def render(payload):
    folder = Path(__file__).parent
    template = (folder / "report.html").read_text()
    js = (folder / "report.js").read_text()
    return template.replace("/*REPORT_JS*/", js).replace("/*PAYLOAD*/", encode(payload))


def build(
    src: training.Sources,
    reviewer: Path,
    score: str,
    audit: str,
    replay: str,
    check: str,
):
    root = src.root
    inputs = ids.read(reviewer / "review.json", audit)
    eq = ids.read(root / "review/equations.json", inputs["inputs"])
    book = ids.read(root / "scores/manifest.json", score)
    lock = ids.read(root / "lock.json", book["lock"])
    ablation = ids.read(root / "ablation/manifest.json", replay)
    checkbook = ids.read(root / "independent/manifest.json", check)
    if (
        eq["selection"] != lock["selection"]
        or inputs["selection"] != lock["selection"]
        or ablation["joint"] != panel.JOINT
        or checkbook["predictions"] != book["predictions"]
    ):
        raise ValueError("Unrelated independent results")
    old, changes = history.compare(src)
    results, slots, lookup = diagnostics.reports(src, score)
    stats = diagnostics.summary(results, slots, lookup)
    systems = {}
    controls = []
    summaries = []
    clauses = []
    clipped = []
    for sys, (brief, p, n, qs, out, answers) in sorted(lookup.items()):
        k = p["key"]
        merged = grade_join(p, eq, inputs)
        tests = ids.read(root / "ablation" / k / "options.json", ablation["tasks"][k])
        xcheck = ids.read(
            root / "independent" / k / "comparison.json", checkbook["tasks"][k]
        )
        if (
            tests["key"] != k
            or xcheck["key"] != k
            or xcheck["events"].keys() != out.keys()
            or any(not v for v in xcheck["events"].values())
        ):
            raise ValueError("Incomplete solver check")
        for name, test in tests["modes"].items():
            controls.append(
                {
                    "system": sys,
                    "mode": name,
                    **{z: t for z, t in test.items() if z != "order"},
                }
            )
        for model, detail in merged.items():
            for g in detail["automatic"]:
                clauses.append(
                    {
                        "system": sys,
                        "model": model,
                        "criterion": g["kind"],
                        "source": g["source"],
                        "target": g["target"],
                        "automatic": g["status"],
                        "veto": g["veto"],
                        "citation": g["citation"],
                        "quote": g["quote"],
                        "review_overall": detail["public"]["joint"],
                    }
                )
        for method, choice in p["choices"].items():
            if method.endswith("/primary"):
                group = method.split("/")[0]
                if p["groups"][group]["primary"] != p["groups"][group]["reference"]:
                    clipped.append([sys, method])
            row = stats["table"][method]["systems"][sys]
            grade = merged[row["model"]]["public"]
            row["review"] = grade["joint"]
            row["automatic"] = choice["grade"]
            summaries.append(
                {
                    "system": sys,
                    "policy": method,
                    **row,
                    "citation_complete": p["coverage"]["cited_all_bullets"],
                    "review_reason": grade["reason"],
                }
            )
        texts = brief.text.splitlines()
        bullets = [
            s.strip()
            for s in brief.text.split("B. ", 1)[0].splitlines()
            if s.strip().startswith(("- ", "* ", "• "))
        ]
        systems[sys] = {
            "key": k,
            "targets": brief.task.names("targets"),
            "labels": brief.keys,
            "hypotheses": merged,
            "requirements": bullets,
            "citation": p["coverage"],
            "choice": p["choices"],
            "unbound": [texts[int(x[1:]) - 1] for x in p["coverage"]["unbound"]],
            "forecast": traces(qs, answers, out),
            "flow": stages([x for x in slots if x["system"] == sys]),
            "census": n["evidence"]["counts"],
            "masked": tests["identical_after_renaming"],
            "replayed": max(
                r["max_sd"]
                for fields in xcheck["events"].values()
                for r in fields.values()
            ),
            "nmse": {
                r["policy"]: {
                    v["event"]: v["validation_nmse"]
                    for v in results
                    if v["system"] == sys and v["policy"] == r["policy"]
                }
                for r in summaries
                if r["system"] == sys
            },
        }
    for row in stats["table"].values():
        row["reviews"] = dict(Counter(x["review"] for x in row["systems"].values()))
    stats["paired_decisions"] = changes
    stats["switches"] = clipped
    stats["ablation"] = {
        mode: {
            field: sum(r[field] for r in controls if r["mode"] == mode)
            for field in (
                "structures",
                "both",
                "same_as_registered",
                "training_exclusions",
            )
        }
        for mode in sorted({r["mode"] for r in controls})
    }
    stats["fitting"] = stages(slots)
    stats["masked"] = sum(r["masked"] for r in systems.values())
    stats["integrator_gap"] = max(r["replayed"] for r in systems.values())
    provenance = {
        "scores": score,
        "review": audit,
        "graph_replay": replay,
        "integrator": check,
        "lock": book["lock"],
        "predictions": book["predictions"],
        "decisions": lock["selection"],
        "fitting": panel.JOINT,
        "earlier": history.HISTORY,
    }
    for r in results:
        r["per_output"] = encode(r["per_output"])
    paired = [
        row
        for c in stats["contrasts"]
        if not c["right"].endswith("/scientific")
        for row in diagnostics.partition(stats["table"], c["left"], c["right"])
    ]
    earlier = history.partition(old, changes)
    graphs = [
        {
            "system": name,
            "arm": arm,
            **diagnostics.opportunities(
                [r for r in slots if r["arm"] == arm and r["system"] == name]
            ),
        }
        for name in systems
        for arm in ("H", "J")
    ]
    exports = {
        "events": results,
        "systems": summaries,
        "fitting": slots,
        "requirements": clauses,
        "previous": old,
        "nominations": controls,
        "matched": paired,
        "graphs": graphs,
        "prior_hybrid": earlier,
    }
    for name, values in exports.items():
        (root / (name + ".csv")).write_text(diagnostics.csv_table(values))
    (root / "REPORT.html").write_text(
        render(
            {
                "stats": stats,
                "systems": systems,
                "pins": provenance,
                "paired": paired,
                "graphs": graphs,
                "earlier": earlier,
            }
        )
    )
    payload = locks.plain({"stats": stats, "pins": provenance})
    return ids.write(root / "audit.json", payload)[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("reviewer", type=Path)
    p.add_argument("scores")
    p.add_argument("audit")
    p.add_argument("ablation")
    p.add_argument("solver")
    a = p.parse_args()
    print(
        build(
            training.Sources.at(a.base, a.root),
            a.reviewer,
            a.scores,
            a.audit,
            a.ablation,
            a.solver,
        )
    )
