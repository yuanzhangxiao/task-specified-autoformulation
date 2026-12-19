"""Post-selection evidence. Nothing here feeds model building or fitting."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import (
    audit,
    matrix,
    measure,
    pathways,
    policy,
    score,
    strict,
    strict_score,
    structure,
    study,
)

REPORT_ARMS = (
    "original",
    "coefficients",
    "levels",
    "response",
    "selected",
    "restricted",
    "existing",
    "strict",
)
DETAIL_ARMS = ("original", "selected", "strict", "response", "levels")


def _detail(pair: dict, curves: dict) -> dict:
    time, y, f = measure.changes(pair, curves)
    i, j = int(np.argmin(y / pair["observed"])), int(np.argmin(f / pair["observed"]))
    return {
        "opposite": float(y[i]),
        "opposite_time": float(time[i]),
        "forecast_opposite": float(f[j]),
        "forecast_opposite_time": float(time[j]),
        "max_error": float(max(abs(f - y))),
    }


def _describe(m, rows, a, companions, reference, curves):
    q, cv = audit.baseline(m, rows)
    fit = m["fit"]
    comparisons = [a, *companions]
    checks = {p["target"]: measure.lookup(q, p) | _detail(p, cv) for p in comparisons}
    protected = [other["target"] for other in companions]
    paths = pathways.attribute(m, rows, cv, a, protected) if protected else None
    changes = {
        n: max(
            float(
                np.max(
                    abs(np.subtract(cv[k]["predicted"][n], curves[k]["predicted"][n]))
                )
            )
            for k in cv
        )
        for n in fit["scales"]
    }
    try:
        exact = matrix.discrepancy(m, rows, cv)
    except ValueError:
        exact = None
    return {
        "checks": checks,
        "counts": measure.counts(q),
        "paths": paths,
        "matrix_error": exact,
        "nmse": q["nmse"],
        "per_target": q["per_target"],
        "event_loss": q["events"],
        "parameters": fit["parameters"],
        "formula": m["spec"]["formula"]["equations"],
        "initializers": m["spec"]["formula"]["initializers"],
        "types": m["spec"]["graph"]["variable_types"],
        "predictions": {i: v["predicted"] for i, v in cv.items()},
        "identity": m["artifact_sha256"],
        "complexity": list(structure.complexity(m)),
        "maximum_changes": changes,
        "lost": measure.preserved(reference, q, a),
    }


def example(models: dict, rows: list[dict]) -> dict:
    m = models["original"]
    reference, curves = audit.baseline(m, rows)
    a = measure.priorities(reference)[0]
    peers = measure.related(reference, a)
    results = {}
    for arm, model in models.items():
        if not model:
            continue
        results[arm] = _describe(model, rows, a, peers, reference, curves)
    return {
        "models": results,
        "pair": a,
        "companions": peers,
        "scales": reference["scales"],
        "lower_bound": measure.fixed_control_bound(a, reference, curves),
        "contract": m["contract"],
        "rows": rows,
    }


def _candidates(parent, first, second):
    alt = strict.compare(parent, first, second)
    result = first["experiment"]
    return {k: policy.candidate(result, k) for k in score.ARMS} | alt


def _compact(audit):
    return {
        "nmse": audit.get("nmse"),
        "eligible": audit["eligible"],
        "protected": audit["protected"],
        "primary": audit.get("primary"),
        "companions": audit.get("companions", []),
        "per_target": audit.get("per_target"),
        "maximum_changes": audit.get("max_abs_change"),
        "reasons": audit.get("reasons", []),
    }


def dossier(ex: dict, first: dict, second: dict):
    trial = first["experiment"]
    model = ex["payload"]["choice"]["model"]
    options = _candidates(model, first, second)
    existing = trial["diagnostic"]
    ranks = {
        arm: None
        if not v
        else {
            "id": v["id"],
            "complexity": v["complexity"],
            "review": _compact(v["audit"]),
        }
        for arm, v in options.items()
    }
    slots = []
    for data in trial["slots"]:
        recs = data["records"]
        slots.append(
            {
                "arm": data["arm"],
                "slot": data["slot"],
                "status": data["local"]["status"],
                "fits": data["local"].get("fits"),
                "evaluations": data["local"].get("evaluations"),
                "jacobians": data["local"].get("diagnostics", {}).get("jacobians"),
                "profile": data["profile"]["status"],
                "rollouts": data["profile"].get("diagnostics", {}).get("rollouts", 0),
                "checks": {r["origin"]: _compact(r["audit"]) for r in recs},
            }
        )
    for data in second["attempts"]:
        r = data["record"]
        slots.append(
            {
                "arm": "restricted",
                "slot": data["slot"],
                "status": data["fit"]["status"],
                "fits": data["fit"].get("fits"),
                "evaluations": data["fit"].get("evaluations"),
                "jacobians": data["fit"].get("diagnostics", {}).get("jacobians"),
                "profile": "none",
                "rollouts": 0,
                "checks": {"local": _compact(r["audit"])} if r else {},
            }
        )
    return {
        "before": existing,
        "selected": ranks,
        "slots": slots,
        "screen_rollouts": trial["menu"]["completed_screen_rollouts"],
        "proposals": {
            k: [trial["menu"]["menu"][i] for i in trial["menu"]["order"][k]]
            for k in ("response", "levels")
        },
        "private": second["permitted"],
    }


def _contrast_map(record):
    return {
        (fold, measure.key(p)): p
        for fold, c in record["checks"].items()
        for p in c["pairs"]
        if p["informative"]
    }


def _paired(base, arm):
    a, b = _contrast_map(base), _contrast_map(arm)
    shared = a.keys() & b.keys()
    return {
        "matched": len(shared),
        "unmatched": len(a.keys() - b.keys()),
        "lost": sum(a[k]["resolved"] and not b[k]["resolved"] for k in shared),
        "new": sum(not a[k]["resolved"] and b[k]["resolved"] for k in shared),
        "adequate_lost": sum(a[k]["adequate"] and not b[k]["adequate"] for k in shared),
        "adequate_new": sum(not a[k]["adequate"] and b[k]["adequate"] for k in shared),
        "total": sum(x["resolved"] for x in b.values()),
    }


def _matched(before: list[dict], after: list[dict]) -> dict:
    """Keep coverage failures visible and compare errors on identical omissions."""
    shared = []
    missing = 0
    statuses = Counter()
    for a, b in zip(before, after, strict=True):
        if (a["fold"], a["event"]) != (b["fold"], b["event"]):
            raise ValueError("Mismatched omissions")
        statuses[b["status"]] += 1
        if a["status"] == b["status"] == "forecast":
            shared.append((a["nmse"], b["nmse"]))
        elif a["status"] == "forecast":
            missing += 1
    return {
        "requested": len(before),
        "statuses_omitted": dict(statuses),
        "missing": missing,
        "matched": len(shared),
        "before_matched": fmean(a for a, _ in shared) if shared else None,
        "after_matched": fmean(b for _, b in shared) if shared else None,
        "mean": fmean(b for _, b in shared)
        if shared and len(shared) == len(before)
        else None,
        "improved": sum(b < a for a, b in shared),
        "worse": sum(b > a for a, b in shared),
    }


def _sums(active, reports):
    """Use the flagged omissions as a fixed denominator, including fallbacks."""
    summary = {}
    for arm in REPORT_ARMS:
        versions = [q["selected"][arm] for q in active.values()]
        reviewed = [v for v in versions if v]
        slots = [
            entry
            for rec in active.values()
            for entry in rec["slots"]
            if entry["arm"] == arm
        ]
        keys = [
            (n, k)
            for n, case in reports.items()
            for k, v in case["original"]["events"].items()
            if n + "/" + v["fold"] in active
        ]
        y = [reports[n][arm]["events"][k] for n, k in keys]
        x = [reports[n]["original"]["events"][k] for n, k in keys]
        paired = [_paired(data["original"], data[arm]) for data in reports.values()]
        summary[arm] = {
            "eligible": len(reviewed),
            "full": sum(
                w["selected"][arm] is not None and k.endswith("/full")
                for k, w in active.items()
            ),
            "permitted_slots": len(slots),
            "slots_with_pass": sum(
                any(d["eligible"] for d in slot["checks"].values()) for slot in slots
            ),
            "statuses": dict(Counter(s["status"] for s in slots)),
            "fits": sum(s["fits"] or 0 for s in slots),
            "eval": sum(s["evaluations"] or 0 for s in slots),
            "jacobians": sum(s["jacobians"] or 0 for s in slots),
            "profiles": sum(s["profile"] == "profiled" for s in slots),
            "profile_rollouts": sum(s["rollouts"] for s in slots),
            **_matched(x, y),
            "checkpoints": sum(len(s["checks"]) for s in slots),
            "passes": sum(
                sum(r["eligible"] for r in s["checks"].values()) for s in slots
            ),
            "pairs": {k: sum(d[k] for d in paired) for k in paired[0]},
        }
    return summary


def _brief_control(root: Path):
    result = sealed_read(root / "summary.json")
    reports = sealed_read(root / "decisions.json")
    if reports["artifact_sha256"] != result["decisions"]:
        raise ValueError("Changed control")
    out = {}
    for name, x in result["scores"].items():
        item = policy.candidate(reports["results"][name])
        selected = item["model"] if item else {}
        out[name] = {
            "id": x["selected"],
            "decision": x["decision"],
            "theta": selected.get("fit", {}).get("parameters", {}),
            "equations": selected.get("spec", {})
            .get("formula", {})
            .get("equations", {}),
            "before": {k: v for k, v in x["before"].items() if k != "contrasts"},
            "after": {k: v for k, v in x["after"].items() if k != "contrasts"},
        }
    return out


def _scored(root: Path, name: str):
    one = sealed_read(root / "scores" / f"scores-{name}.json")["value"]
    two = sealed_read(root / "strict-scores" / f"scores-{name}.json")["value"]
    if one["original"] != two["original"]:
        raise ValueError("Different registered forecasts")
    return one | two


def _event_records(reports: dict):
    result = []
    for name, table in reports.items():
        for key, item in table["original"]["events"].items():
            row = {
                "packet": name,
                "fold": item["fold"],
                "event": key,
                "route": item["route"],
            }
            for arm in REPORT_ARMS:
                e = table[arm]["events"][key]
                row[arm] = e.get("nmse")
                row[arm + "_status"] = e["status"]
                row[arm + "_model"] = table[arm]["fits"][item["fold"]]["chosen"]
            result.append(row)
    return result


def _csv(dest: Path, events: list):
    with dest.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(events[0]))
        out.writeheader()
        out.writerows(events)


def _series(packet):
    y = packet["pair"]
    by = {r["trajectory_id"]: r for r in packet["rows"]}
    result = []
    for p in [y, *packet["companions"]]:
        on, off, k = p["on"], p["off"], p["target"]
        for i, t in enumerate(by[on]["time"]):
            row = {
                "target": k,
                "time": t,
                "on": on,
                "off": off,
                "input": by[on]["inputs"][p["driver"]][i],
            }

            def add(label, a, b, row=row):
                row[label + "_on"] = a
                row[label + "_off"] = b
                row[label + "_difference"] = a - b

            add("observed", by[on]["targets"][k][i], by[off]["targets"][k][i])
            for name, v in packet["models"].items():
                curves = v["predictions"]
                add(name, curves[on][k][i], curves[off][k][i])
            result.append(row)
    return result


def _report(root, parent, public, name, stamp, other):
    main = sealed_read(root / "scores" / "summary.json")
    direct = sealed_read(root / "strict-scores" / "summary.json")
    if (
        main["decisions"] != stamp["artifact_sha256"]
        or direct["decisions"] != stamp["artifact_sha256"]
        or direct["strict"] != other["artifact_sha256"]
    ):
        raise ValueError("Mismatch between scores and locked procedures")
    records = {}
    reports = {}
    negatives = {}
    panel = {}
    routes = Counter()
    choices = {}
    for case, folds in stamp["cases"].items():
        scores = _scored(root, case)
        reports[case] = scores
        panel[case] = {arm: s["stats"] for arm, s in scores.items()}
        for fold in folds:
            e, d = score._load(public / case, root / "study", parent, fold, stamp)
            x = sealed_read(root / "strict" / case / fold / "isolated.json")
            if x["artifact_sha256"] != other["results"][case][fold]:
                raise ValueError("Changed isolated result")
            routes[(e["engine"], e["route"], d["experiment"]["decision"])] += 1
            if e["route"] == "abstain":
                failure = sealed_read(parent / case / fold / "base" / "export.json")
                if failure["artifact_sha256"] != e["base"]["digest"]:
                    raise ValueError("Changed refusal")
                negatives[case + "/" + fold] = {
                    "reason": failure["choice"]["reason"],
                    "omitted": len(folds[fold]["omit"]),
                }
            if x.get("primary"):
                records[case + "/" + fold] = dossier(e, d, x)
                if (case, fold) == (name, "full"):
                    model = e["payload"]["choice"]["model"]
                    options = _candidates(model, d, x)
                    choices = {
                        k: (
                            model
                            if k == "original"
                            else options[k]["model"]
                            if options[k]
                            else None
                        )
                        for k in DETAIL_ARMS
                    }
    if not choices:
        raise ValueError("Choose a packet with an active full training comparison")
    _, rows = release.packet(public / name)
    focus = example(choices, rows)
    events = _event_records(reports)
    ledger = {i: t["events"] for i, t in reports[name].items()}
    held = {
        i: {s: {k: v for k, v in e.items() if k != "predicted"} for s, e in v.items()}
        for i, v in ledger.items()
    }
    totals = main["results"] | direct["results"]
    stats = _sums(records, reports)
    refusal_counts = Counter()
    for v in negatives.values():
        refusal_counts[v["reason"]] += v["omitted"]
    return (
        {
            "name": name,
            "records": records,
            "study": stamp["artifact_sha256"],
            "exact": other["artifact_sha256"],
            "refusals": dict(refusal_counts),
            "coverage": [
                {"engine": k[0], "route": k[1], "action": k[2], "count": v}
                for k, v in sorted(routes.items())
            ],
            "totals": totals,
            "by_arm": stats,
            "panels": panel,
            "example": focus,
            "held": held,
            "controls": _brief_control(root / "controls"),
            "folds": {
                key: {arm: reports[name][arm]["fits"][key] for arm in REPORT_ARMS}
                for key in stamp["cases"][name]
            },
        },
        events,
        choices,
    )


def run(root: Path, parent: Path, public: Path, name: str, out: Path):
    paths = sorted(
        x for x in public.iterdir() if x.is_dir() and (x / "train.json").is_file()
    )
    stamp = study.verified(root / "study", paths)
    other = strict.verified(root / "strict", paths, stamp)
    with _lock(out):
        pin = locks.pin(
            out,
            {
                "first": stamp["artifact_sha256"],
                "second": other["artifact_sha256"],
                "name": name,
            },
            {
                "methods": strict.implementation(),
                "report": {
                    p.name: content_hash(p.read_text())
                    for p in [
                        Path(__file__),
                        Path(matrix.__file__),
                        Path(pathways.__file__),
                        Path(score.__file__),
                        Path(strict_score.__file__),
                    ]
                },
            },
        )
        body, events, models = _report(root, parent, public, name, stamp, other)
        sealed = sealed_write(out / "evidence.json", locks.plain(body | {"plan": pin}))
        _csv(out / "omissions.csv", events)
        _csv(out / "intervention.csv", _series(body["example"]))
        sealed_write(
            out / "models.json",
            {"public": name, "training_only": True, "models": models},
        )
        return sealed


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parents", "public", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--case", required=True)
    args = cli.parse_args()
    report = run(args.root, args.parents, args.public, args.case, args.out)
    print(json.dumps(report["by_arm"], indent=2))
