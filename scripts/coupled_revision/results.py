"""Aggregate every training event and show repeated presentations explicitly."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import audit, effort, ledger, protocol, records, trial

ARMS = audit.ARMS


def choices(case):
    return {"parent": case["parent"]["base"], **case["arms"]}


def report(case, arm):
    return choices(case)[arm]["review"]["report"]


def compare(reference, contender):
    """Return changes with the sign of improvement and the predeclared margin."""
    difference = reference - contender
    floor = max(1e-4, 0.05 * min(reference, contender))
    return {
        "difference": difference,
        "margin": floor,
        "numeric": "lower"
        if difference > 0
        else "higher"
        if difference < 0
        else "equal",
        "practical": "lower"
        if difference > floor
        else "higher"
        if difference < -floor
        else "tie",
    }


def pairs(scores, control, challenger):
    pairs = [compare(s[control], s[challenger]) for s in scores]
    baseline = fmean(r[control] for r in scores)
    difference = fmean(p["difference"] for p in pairs)
    return {
        "reference": control,
        "contender": challenger,
        "numeric": dict(Counter(p["numeric"] for p in pairs)),
        "practical": dict(Counter(p["practical"] for p in pairs)),
        "mean_reduction": difference,
        "mean_fraction": difference / baseline if baseline else None,
        "median_reduction": median(p["difference"] for p in pairs),
        "min_reduction": min(p["difference"] for p in pairs),
        "max_reduction": max(p["difference"] for p in pairs),
    }


def grouped(scores, groups, comparisons):
    """Average within each group first. No independence assumption is needed."""
    if not scores or len(groups) != len(scores):
        raise ValueError("Incomplete grouping")
    keys = list(scores[0])
    by_group = defaultdict(list)
    for group, values in zip(groups, scores, strict=True):
        by_group[group].append(values)
    aggregated = [
        {k: fmean(c[k] for c in cases) for k in keys} for cases in by_group.values()
    ]
    return {
        "n": len(aggregated),
        "means": {k: fmean(s[k] for s in aggregated) for k in keys},
        "paired": {b + "_vs_" + a: pairs(aggregated, a, b) for a, b in comparisons},
    }


def fixed_misses(case):
    """Keep measuring the same observed locations if a signed flag disappears."""
    curves = {c["id"]: c for c in case["curves"]}
    out = []
    for old in report(case, "parent")["repeated"]:
        row = curves[old["trajectory_id"]]
        key = old["target"]
        j = old["index"]
        obs = row["observed"][key][j]
        values = {a: abs(row["forecast"][a][key][j] - obs) for a in ARMS}
        if abs(values["parent"] - abs(old["error"])) > 1e-9:
            raise ValueError("Feature not on its original trajectory")
        out.append(
            {
                "target": key,
                "trajectory": row["id"],
                "kind": old["kind"],
                "time": old["time"],
                "index": j,
                "abs": values,
                "abs_sd": {a: v / case["scales"][key] for a, v in values.items()},
            }
        )
    return out


def summary(cases, arm):
    outputs = [report(c, arm) for c in cases]
    errors = [r["nmse"] for r in outputs]
    events = [fmean(v.values()) for r in outputs for v in r["events"].values()]
    flags = [r["repeated"] for r in outputs]
    fixed = [p["abs_sd"][arm] for c in cases for p in fixed_misses(c)]
    contrasts = [p for r in outputs for p in r["contrasts"]["pairs"]]
    rare = [p for p in contrasts if p["mandatory"]]
    twins = [m for r in outputs for m in r["landmarks"] if m["observed_pair"]]
    additions = [v for c in cases for v in choices(c)[arm]["model"]["terms"]]
    kinds = [
        c["ports"][v["port"]]["mode"]
        for c in cases
        for v in choices(c)[arm]["model"]["terms"]
    ]
    return {
        "n": len(cases),
        "mean": fmean(errors),
        "median": median(errors),
        "p90": float(np.quantile(errors, 0.9)),
        "maximum": max(errors),
        "events": len(events),
        "event_mean": fmean(events),
        "event_median": median(events),
        "event_p90": float(np.quantile(events, 0.9)),
        "event_maximum": max(events),
        "flagged": sum(map(bool, flags)),
        "locations": sum(map(len, flags)),
        "original_flags_mae_sd": fmean(fixed) if fixed else None,
        "original_flags_median_abs_sd": median(fixed) if fixed else None,
        "retained_reversals": sum(m["reversal_retained"] for m in twins),
        "observed_reversals": len(twins),
        "pair_total": len(contrasts),
        "pair_changed_auxiliary": sum(
            bool(c["changed_auxiliaries"]) for c in contrasts
        ),
        "informative": sum(c["informative"] for c in contrasts),
        "correct_sign": sum(c["sign_ok"] for c in contrasts),
        "adequate": sum(c["adequate"] for c in contrasts),
        "rare_total": len(rare),
        "rare_adequate": sum(c["adequate"] for c in rare),
        "terms": len(additions),
        "sources": dict(Counter(v["source"] for v in additions)),
        "modes": dict(Counter(kinds)),
        "number_of_edits": dict(
            Counter(str(len(choices(c)[arm]["model"]["terms"])) for c in cases)
        ),
        "changed": sum(
            choices(c)[arm]["model"] != choices(c)["parent"]["model"] for c in cases
        ),
        "other_method_mean": fmean(c["checks"][arm]["other_nmse"] for c in cases),
        "max_score_gap": max(c["checks"][arm]["max_score_gap"] for c in cases),
        "max_other_gap_sd": max(c["checks"][arm]["gap_sd"] for c in cases),
    }


def repairs(cases):
    branches = ("A", "B", "C")
    scores = [{a: report(c, a)["nmse"] for a in ARMS} for c in cases]
    comparisons = [("parent", "A"), ("A", "B"), ("B", "C"), ("A", "C")]
    names = [c["case"] for c in cases]
    labels = [c["panel"] for c in cases]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate variant")
    events = [
        {a: fmean(report(c, a)["events"][event].values()) for a in ARMS}
        for c in cases
        for event in report(c, "parent")["events"]
    ]
    stats = {
        "arms": {a: summary(cases, a) for a in ARMS},
        "by_variant": grouped(scores, names, comparisons),
        "by_panel": grouped(scores, labels, comparisons),
        "by_event": grouped(events, list(range(len(events))), comparisons),
        "scope": dict(Counter(c["parent"]["scope"] for c in cases)),
        "calibration": dict(Counter(c["parent"]["calibration"] for c in cases)),
        "mechanisms": dict(Counter(c["parent"]["mechanisms"]["paths"] for c in cases)),
        "conditions": dict(
            Counter(c["parent"]["mechanisms"]["necessary_conditions"] for c in cases)
        ),
        "variant_costs": {
            a: ledger.cost([s for c in cases for s in c["arms"][a]["slots"]])
            for a in branches
        },
    }
    actual = {
        s["tag"]: s for c in cases for a in branches for s in c["arms"][a]["slots"]
    }
    stats["physical"] = ledger.cost(list(actual.values()))
    stats["variants"] = {
        name: {
            "panel": c["panel"],
            "scores": s,
            "n": c["count"],
            "scope": c["parent"]["scope"],
            "paths": c["parent"]["mechanisms"]["paths"],
            "method": c["record"]["method"],
            "comparisons": {
                b + "_vs_" + a: compare(s[a], s[b]) for a, b in comparisons
            },
            "worst": {a: report(c, a)["worst"] for a in ARMS},
            "per_target": {a: report(c, a)["per_target"] for a in ARMS},
            "flags": {a: len(report(c, a)["repeated"]) for a in ARMS},
            "promotions": c["promotions"],
            "activation": c["screens"]["final"]["activation"]["ask"],
            "provider_status": c["provider"].get("status", "not_requested"),
            "retained": {
                a: [
                    c["ports"][v["port"]]["name"] + " / " + v["operation"]
                    for v in c["arms"][a]["model"]["terms"]
                ]
                for a in branches
            },
        }
        for name, c, s in zip(names, cases, scores, strict=True)
    }
    return stats


def provider(cases, root):
    responses = [c["provider"] for c in cases if c["provider"]]
    selection = [c for c in cases if c["provider"]]
    charged = [p for p in responses if p["charged"] == p["label"]]
    offered = [
        o
        for c in selection
        for o in c["screens"]["final"]["operations"]
        if o["source"] == "20b"
    ]
    fitted = [
        [
            s
            for s in c["arms"]["C"]["slots"]
            if s["term"] and s["term"]["source"] == "20b"
        ]
        for c in cases
    ]
    chosen = [
        c
        for c in cases
        if any(t["source"] == "20b" for t in c["arms"]["C"]["model"]["terms"])
    ]
    files = (
        (root / "dispatch" if (root / "dispatch/mapping.json").exists() else root)
        / "20b"
        / "generate-responses"
    )
    archived = [
        json.loads((files / (p["label"] + ".json")).read_text()) for p in charged
    ]
    return {
        "logical": len(selection),
        "physical": len(charged),
        "recurring": sum(
            bool(c["screens"]["final"]["activation"]["repeated"]) for c in selection
        ),
        "status": dict(Counter(r["status"] for r in responses)),
        "physical_status": dict(Counter(r["status"] for r in charged)),
        "finish": dict(
            Counter(
                str(r["response"]["choices"][0]["finish_reason"])
                if r.get("status") == "responded"
                else str(r.get("status"))
                for r in archived
            )
        ),
        "tokens": {
            k: sum((r.get("usage") or {}).get(k, 0) for r in charged)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
        "seconds": sum(r.get("seconds", 0) for r in archived),
        "operations": dict(Counter(v["status"] for v in offered)),
        "fitted": sum(map(len, fitted)),
        "variants_fitted": sum(map(bool, fitted)),
        "retained": len(chosen),
        "panels_retained": len({c["panel"] for c in chosen}),
        "shared_final_slots": sum(
            a["tag"] == b["tag"]
            for c in cases
            for a, b in zip(
                c["arms"]["B"]["slots"][-3:], c["arms"]["C"]["slots"][-3:], strict=True
            )
        ),
    }


def work(cases, root):
    """Use leaf times for fits. Parent-stage times include their children."""
    timings = defaultdict(list)
    distinct = Counter()
    for case in cases:
        path = root / "runs" / case["ref"]["public"]
        receipts = [
            json.loads(s) for s in (path / "timing.jsonl").read_text().splitlines()
        ]
        times = {(r["part"], r["key"]): r for r in receipts}
        if len(times) != len(receipts):
            raise ValueError("Repeated work in cost file")
        for k, entry in case["arms"].items():
            attempts = set()
            for s in entry["slots"]:
                fit = trial.source(path, s["tag"], s["key"])
                config = sealed_read(path / (s["tag"] + "-intent.json"))["identity"]
                attempts.add(
                    content_hash(
                        [
                            config[3],
                            config[5],
                            fit.get("coords"),
                            fit.get("steps"),
                            s["mode"],
                        ]
                    )
                )
                timings[k].append(times[(s["tag"], s["key"])])
            distinct[k] += len(attempts)
        for r in receipts:
            name = r["part"]
            if name.startswith("fit-"):
                timings["audit" if "-audit" in name else "solver"].append(r)
            elif name in {
                "initial_profile",
                "round_one",
                "round_two",
                "refit_profile",
                "competition",
            }:
                timings[name].append(r)
    return {
        "distinct_solver_inputs": dict(distinct),
        "timing": {
            k: {
                "runs": len(rows),
                "sum_cpu_s": sum(r["cpu"] for r in rows),
                "sum_wall_s": sum(r["wall"] for r in rows),
            }
            for k, rows in timings.items()
        },
    }


def control(cases, folder, manifest):
    stored = sealed_read(folder / "results.json")
    records.same(stored["source"], manifest, "Unmatched effort comparison")
    plan = sealed_read(folder / "plan.json")
    records.same(plan["code"], effort._code(), "Changed control implementation")
    tasks = stored["tasks"]
    if (
        set(tasks) != {c["case"] for c in cases}
        or plan["artifact_sha256"] != stored["plan"]
    ):
        raise ValueError("Different control roster or plan")
    arms = ("refit", "expand")
    scores = []
    logs = defaultdict(list)
    timing = defaultdict(list)
    skipped = Counter()
    means = {}
    for case in cases:
        t = tasks[case["case"]]
        d, k = protocol.assignment(folder, stored["plan"], case["ref"])
        r = sealed_read(d / "result.json")
        if r["key"] != k or t["sha256"] != r["artifact_sha256"]:
            raise ValueError("Changed secondary study")
        for item in (
            json.loads(s) for s in (d / "timing.jsonl").read_text().splitlines()
        ):
            timing[item["part"].split("-")[0]].append(item)
        s = {}
        for label in arms:
            v = r["data"][label]
            logs[label].extend(v["slots"])
            skipped[label] += sum(s["calls"] == 0 for s in v["slots"])
            s[label] = v["winner"]["review"]["report"]["nmse"]
            if s[label] != t[label]["mean"]:
                raise ValueError("Changed control score")
        scores.append(s)
        means[case["case"]] = s
    return {
        "sha256": stored["artifact_sha256"],
        "by_variant": grouped(scores, range(len(scores)), [arms]),
        "by_panel": grouped(scores, [q["panel"] for q in cases], [arms]),
        "scores": means,
        "no_calls": dict(skipped),
        "cost": {k: ledger.cost(v) for k, v in logs.items()},
        "time_after_common": {
            k: {
                "sum_wall_s": sum(t["wall"] for t in q),
                "sum_cpu_s": sum(t["cpu"] for t in q),
            }
            for k, q in timing.items()
        },
    }


def summarize(path: Path):
    manifest = sealed_read(path / "audit/results.json")
    labels = sealed_read(path / "labels/results.json")
    records.same(labels["source"], manifest["source"], "Different label experiment")
    cases = list(audit.load(path / "audit"))
    if {c["case"] for c in cases} != set(labels["table"]):
        raise ValueError("Differing label coverage")
    checks = [r for table in labels["table"].values() for r in table.values()]
    data = repairs(cases)
    data.update(
        source=manifest["source"],
        audit=manifest["artifact_sha256"],
        labels={
            "decisions": len(checks),
            "same": sum(r["stable_selected"] for r in checks),
            "slots": sum(r["stable_slots"] for r in checks),
            "max_difference": max(abs(r["old"] - r["new"]) for r in checks),
            "sha256": labels["artifact_sha256"],
        },
        provider=provider(cases, path / "study"),
        effort=control(cases, path / "effort", manifest["source"]),
        **work(cases, path / "study"),
    )
    return locks.plain(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    table = summarize(args.root)
    entry = sealed_write(args.root / "summary.json", table)
    print(
        json.dumps(
            {
                k: entry[k]
                for k in (
                    "artifact_sha256",
                    "by_variant",
                    "by_panel",
                    "provider",
                    "labels",
                )
            },
            indent=2,
        )
    )
