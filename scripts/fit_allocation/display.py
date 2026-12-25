"""Build an offline exhibit after scoring. Never use these summaries in fitting."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import records as r
from scripts.transfer_hybrid import render, score, train

from . import (
    calibrate,
    compare,
    consequences,
    contest,
    evidence,
    freeze,
    market,
    profiles,
    study,
)

HERE = Path(__file__).resolve().parent
OLD_MAIN = "10519ff8d66ac3e8a61302010e3de6b31b317f620d1b07148aedf4adb4ece9af"
OLD_SWITCH = "b8712877fa561695e9c1e89dfd0f4af8e7a1e9a2f46a7bb7df4412424ad4f24d"


def display_indices(curves: dict[str, np.ndarray], event: int) -> np.ndarray:
    """Downsample only the display. Keep all endpoints and extrema of every curve."""
    n = next(iter(curves.values())).shape[1]
    indices = set(np.linspace(0, n - 1, min(n, 1000), dtype=int).tolist())
    for v in curves.values():
        indices.update((int(v[event].argmax()), int(v[event].argmin())))
    return np.array(sorted(indices), dtype=int)


def arrays(source, key, spec, lock, active, models, extra):
    """Select every issued curve needed for the displayed schedules."""
    keys = sorted(models)
    predictions = r.load(
        source.dest / "forecasts" / f"{key}.npz",
        lock["arrays"],
        *["p" + i for i in keys],
    )
    (observed,) = r.load(source.data / "vault" / f"{key}.npz", spec["answers"], "y")
    values = {"obs": observed} | {active[k]: p for k, p in extra.items() if k in active}
    for name, p in zip(keys, predictions, strict=True):
        if name in active:
            values[active[name]] = p
    events = []
    for e in range(len(observed)):
        idx = display_indices(values, e)
        events.append(
            {
                "ticks": (spec["cut"] + idx).tolist(),
                "length": int(observed.shape[1]),
                "curves": {
                    m: [float(f"{x:.8g}") for x in pp[e, idx]]
                    for m, pp in values.items()
                },
            }
        )
    return events


def fitted(model: dict, score: dict) -> dict:
    pick = model["pick"]
    return {
        "law": render.equations(model),
        "error": score["mean"],
        "byEvent": score["events"],
        "training": model["training"],
        "reserve": pick["selection"],
        "slot": pick["branch"],
        "retained": sum(bool(q) for q in pick["origins"]),
        "complexity": pick["cost"],
        "fallback": model["refit_fallback"],
    }


def fit_progress(ref: dict, guide: str, ledger: list[int], best: float) -> list[float]:
    """Recompute every incumbent from the identities of the fits actually paid for."""
    values = [ref["D"]["null"]["selection"]]
    for step in ledger:
        item = ref["D" if step > 0 else guide]["fits"][abs(step) - 1]["candidate"]
        values.append(min(values[-1], item["selection"]) if item else values[-1])
    if values[-1] != best:
        raise ValueError("Payment order differs from the selected path")
    return values


def explain(archive: profiles.Archive, tree: dict, ticket: dict) -> list[dict]:
    """Recover values observed at each checkpoint, with no comparison to unpaid fits."""
    session = market.Market(archive)
    notes = []
    policy = tree
    for item in ticket["policy"]:
        node = policy
        question = node.get("ask")
        answer = None
        note = {"at": len(session.log), "question": question}
        if question:
            observed = session.question()
            answer = getattr(observed, question)
            node = node["yes" if answer else "no"]
            note["answer"] = answer
            if question == "guided_leads":
                note["errors"] = [c.best for c in session.cursors]
            elif question == "guided_projects_better":
                note["projections"] = [
                    q.estimated_sse if q else None for q in session.fronts()
                ]
            elif question == "stalled":
                note["errors"] = [session.previous, session.best]
            elif question == "fitting_agrees":
                leader = min(
                    session.options, key=lambda v: (v.fit_loss, v.cost, v.selection)
                )
                note["errors"] = [leader.selection, session.best]
            else:
                raise ValueError("Unknown observation")
        if item != {"at": len(session.log), "d": node["d"], "test": answer}:
            raise ValueError("Different decision")
        notes.append(note | {"d": node["d"]})
        session.previous = session.best
        for i in range(market.WIDTH):
            if not session.step(int(i >= node["d"])):
                raise ValueError("Unfinished trace")
        policy = node.get("next")
    if (
        policy
        or len(session.log) != market.BUDGET
        or any(contest.ticket(session)[k] != ticket[k] for k in ("order", "charges"))
    ):
        raise ValueError("Schedule reconstruction differs")
    return notes


def final_round(source, key, spec, info, row):
    """Collect the sealed predictions for the common third-round parent."""
    if not info:
        return {}, {}, {}, {}
    base = source.dest / "final-round"
    file = ids.read(base / (key + ".json"), info["selection"])
    names = sorted(file["models"])
    curves = r.load(base / (key + ".npz"), info["forecast"], *["p" + x for x in names])
    (y,) = r.load(source.data / "vault" / (key + ".npz"), spec["answers"], "y")
    scores = {
        s: score.loss(y, p, row["variance"]) for s, p in zip(names, curves, strict=True)
    }
    if file["complete"]["D"]["model"] != row["complete"]["D"]["model"]:
        raise ValueError("Different ordinary winner")
    return (
        file["complete"],
        file["models"],
        dict(zip(names, curves, strict=True)),
        scores,
    )


def sample(
    source: evidence.Source, record: tuple, switch: dict, policies: dict, info=None
) -> dict:
    key, spec, row, ref, _, summary, lock, language = record
    stopping = ids.read(
        source.dest / "stopping" / (key + ".json"), switch["selection"]
    )["selected"]
    additional, extra, curves, scores = final_round(source, key, spec, info, row)
    all_models = row["models"] | extra
    all_scores = summary["scores"] | scores
    methods = (
        (*compare.METHODS, "switch", "late") if info else (*compare.METHODS, "switch")
    )
    budget = row["complete"]
    lookup = {}
    cases = {}
    audit = {}
    training = r.training(source.data, key, spec)
    horizon = training.split()[0].x.shape[1]
    for seed in r.SEEDS:
        for arm in calibrate.ARMS:
            guide = train.name(arm, seed)
            archive = profiles.Archive(training, ref["D"], ref[guide])
            for method in methods:
                name = contest.key(arm, seed, method)
                if name in cases:
                    continue
                if method == "switch":
                    rec = stopping[guide]
                    picked = budget[rec["source"]]
                    order = rec["order"]
                else:
                    picked = additional[guide] if method == "late" else budget[name]
                    order = picked["ledger"]["order"]
                mid = picked["model"]
                audit_id = guide + "_" + mid if method != "D" else mid
                if audit_id not in audit:
                    claims = (
                        row["checks"][picked["check"]]
                        if method not in ("switch", "late")
                        else consequences.audit(
                            all_models[mid], language[seed][0]["states"], horizon
                        )
                    )
                    audit[audit_id] = {
                        "statements": claims["claims"],
                        "limits": [x["tail"] for x in claims["terms"]],
                    }
                decisions = []
                if method in ("learned", "guarded"):
                    plan = policies[arm][row["context"]["scope"]][method]["policy"]
                    decisions = explain(archive, plan, picked["ledger"])
                if method == "late":
                    progress = [ref["D"]["null"]["selection"]]
                    for value in picked["internal"]:
                        progress.append(
                            min(progress[-1], value)
                            if value is not None
                            else progress[-1]
                        )
                    if progress[-1] != picked["minimum"]:
                        raise ValueError("Late fit history changed")
                else:
                    progress = fit_progress(ref, guide, order, picked["minimum"])
                cases[name] = {
                    "decisions": decisions,
                    "model": lookup.setdefault(mid, str(len(lookup))),
                    "audit": audit_id,
                    "trajectory": progress,
                    "order": order,
                    "core": picked.get("has_core", True),
                    "ordinary": picked.get("has_d"),
                    "guided": picked["guided"],
                    "funded": picked["sponsored"],
                    "extended": picked["extended"],
                    "trials": picked["trials"],
                    "route": picked.get("ledger", {}).get("policy", []),
                }
    audit_labels = {x: str(i) for i, x in enumerate(audit)}
    for entry in cases.values():
        entry["audit"] = audit_labels[entry["audit"]]
    models = {v: fitted(all_models[k], all_scores[k]) for k, v in lookup.items()}
    return {
        "key": key,
        "label": {k: summary["label"][k] for k in ("group", "system", "output")},
        "dt": spec["dt"],
        "description": spec["description"],
        "rms": row["scale"],
        "models": models,
        "cases": cases,
        "checks": {audit_labels[k]: v for k, v in audit.items()},
        "proposals": {str(s): language[s][0]["states"] for s in r.SEEDS},
        "operators": {str(s): ref[train.name("LF", s)]["operators"] for s in r.SEEDS},
        "events": arrays(source, key, spec, lock, lookup, row["models"], curves),
    }


def show_systems(table: list[dict]) -> list[dict]:
    """Trim the signed score sheet to per-system fields used in the exhibit."""

    def arm(v):
        return {
            k: {metric: r[metric] for metric in ("error", "trials", "guided")}
            for k, r in v.items()
            if k in compare.METHODS
        }

    return [
        {k: f[k] for k in ("system", "group", "outputs")}
        | {v: arm(f[v]) for v in calibrate.ARMS}
        for f in table
    ]


def csv_body(rows):
    """Export numerical comparisons and public dataset names only."""
    out = io.StringIO()
    writer = None
    for row in rows:
        if not writer:
            writer = csv.DictWriter(out, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
    if writer is None:
        raise ValueError("No scored systems")
    return out.getvalue()


def system_rows(sheet):
    for item in sheet["by_system"]:
        info = {k: item[k] for k in ("group", "system", "outputs")}
        for arm in calibrate.ARMS:
            for name in compare.METHODS:
                if arm == "L" and name == "D":
                    continue
                score = item[arm][name]
                yield (
                    info
                    | {"guide": arm if name != "D" else "none", "method": name}
                    | {k: score[k] for k in compare.FIELDS}
                    | {
                        f"matched_trials_{k}": score["prefix"][k]
                        for k in compare.FIELDS
                    }
                )


def event_rows(cases):
    for q in cases:
        for plan, rec in q["cases"].items():
            model = q["models"][rec["model"]]
            for i, error in enumerate(model["byEvent"]):
                yield q["label"] | {
                    "key": q["key"],
                    "strategy": plan,
                    "record": i + 1,
                    "event_nmse": error,
                    "mean_nmse": model["error"],
                    "model": rec["model"],
                    "trials": rec["trials"],
                    "guided": rec["guided"],
                    "nominations": rec["funded"],
                }


def assemble(
    root: Path,
    earlier: Path | None,
    scores: str | None,
    exchange: str | None,
    same_parent: str | None = None,
):
    development = earlier is not None
    if development:
        if scores or exchange:
            raise ValueError("Separate development report required")
        main = ids.read(root / "past-summary.json", OLD_MAIN)
        stops = ids.read(root / "past-switch.json", OLD_SWITCH)
        supplement = None
        paths = [(earlier, root / "development")]
    else:
        if not scores or not exchange:
            raise ValueError("Both external identities are required")
        outcomes = ids.read(root / "outcomes.json", scores)
        main = ids.read(root / "fresh-summary.json", outcomes["primary"])
        stops = ids.read(root / "fresh-switch.json", outcomes["stopping"])
        supplement = ids.read(root / "exchange.json", exchange)
        if supplement["outcomes"] != scores:
            raise ValueError("Different score sheet")
        paths = [freeze.paths(root, label) for label in study.enrollment(root)]
    end = last = None
    if same_parent:
        where = root / "development" if earlier else root
        last = ids.read(where / "final-round-scores.json", same_parent)
        if last["results"] != (scores or OLD_MAIN):
            raise ValueError("Different last-round scores")
        end = ids.read(where / "final-round.json", last["lock"])["panels"]
    entries = []
    _, policies = calibrate.open_policies(root / "calibration", study.POLICY_PIN)
    usage = {"all_tokens": 0, "seconds": 0.0, "requests": 0}
    for (data, dest), ref, item in zip(
        paths, main["inputs"], stops["evidence"], strict=True
    ):
        source = evidence.Source(data, dest, ref["scores"], ref["independent"])
        if item != source.pin() | {"transfer": item["transfer"]}:
            raise ValueError("Different stopping input")
        aux = ids.read(dest / "stopping.json", item["transfer"])
        for record in evidence.load(source):
            info = end[dest.name][record[0]] if end else None
            entries.append(
                sample(source, record, aux["cases"][record[0]], policies, info)
            )
            for pair in record[-1].values():
                for rec in pair:
                    if rec.get("request"):
                        usage["all_tokens"] += rec["tokens"]
                        usage["seconds"] += rec["seconds"]
                        usage["requests"] += 1
    if usage["requests"] != main["cost"]["requests"]:
        raise ValueError("Calls not reconciled")
    entries.sort(
        key=lambda x: (
            x["label"]["group"],
            re.sub(r"\d+", lambda m: m.group().zfill(5), x["label"]["system"]),
            x["label"]["output"],
        )
    )
    return {
        "development": development,
        "method": freeze.METHOD,
        "scores": main[ids.DIGEST],
        "switchId": stops[ids.DIGEST],
        "exchangeId": exchange,
        "last": last["tables"] if last else {},
        "lateId": same_parent,
        "tables": main["tables"],
        "stop": stops["tables"],
        "exchange": supplement["tables"] if supplement else {},
        "systems": show_systems(main["by_system"]),
        "cost": main["cost"] | usage,
        "cases": entries,
    }, main


def embedded(payload: dict) -> str:
    """Untrusted display strings remain JSON data, including literal script tags."""
    return (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )


def render_page(data: dict) -> str:
    base = (HERE / "report.html").read_text()
    for token, name in (("%%CSS%%", "report.css"), ("%%JS%%", "report.js")):
        base = base.replace(token, (HERE / name).read_text())
    return base.replace("%%DATA%%", embedded(data))


def build(
    root: Path,
    target: Path,
    earlier: Path | None,
    scores: str | None,
    exchange: str | None,
    same_parent: str | None = None,
):
    data, sheet = assemble(root, earlier, scores, exchange, same_parent)
    target.mkdir(exist_ok=True, parents=True)
    files = {
        "REPORT.html": render_page(data),
        "systems.csv": csv_body(system_rows(sheet)),
        "events.csv": csv_body(event_rows(data["cases"])),
    }
    for name, body in files.items():
        path = target / name
        if path.is_symlink():
            raise ValueError("Unexpected report link")
        path.write_text(body)
    return {name: ids.sha(target / name) for name in files}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--earlier", type=Path)
    p.add_argument("--scores")
    p.add_argument("--exchange")
    p.add_argument("--same-parent")
    arg = p.parse_args()
    print(
        json.dumps(
            build(
                arg.root,
                arg.target,
                arg.earlier,
                arg.scores,
                arg.exchange,
                arg.same_parent,
            ),
            indent=2,
        )
    )
