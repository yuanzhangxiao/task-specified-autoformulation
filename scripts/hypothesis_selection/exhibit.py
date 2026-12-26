"""Assemble an offline audit with candidate ledgers, equations and event curves."""

from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

from scripts.efficient_assessment import transfer
from scripts.feedback_paths import audit, exhibit, issue, tables, trials
from scripts.formal_evaluation import identity as ids
from scripts.ordered_assessment.storage import read
from scripts.route_replay import api

from . import opportunity, scoring, selection
from .selection import ARMS, RULES


def _candidates(study, key, brief, choice, proposals, parent_proof):
    info, records = issue.read_trials(study.folder / "fits" / key, choice["training"])
    parent = api.load_parent(study.replay / "parents" / key, info["parent"])
    shells = exhibit.descriptions(
        brief, info, records, {"models": {}, "arms": {}}, parent, proposals
    )
    for name, review in choice["models"].items():
        p = (
            audit.Profile.parent(brief, parent_proof)
            if name == "parent"
            else audit.Profile.revised(brief, records[name])
        )
        shells["list"][name].update(
            {
                "review": review,
                "active": sorted((s, t, v) for (s, t), v in p.active.items()),
                "latent": p.latent,
            }
        )
    return shells | {
        "selection": choice["selected"],
        "sets": choice["portfolios"],
        "digest": choice[ids.DIGEST],
        "behavior_replays": choice["behavior_replays"],
    }


def matched_pairs(rows: list[dict]) -> list[dict]:
    """Find single changes for visual comparison without consulting outcomes."""
    out = []
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if a["time"] != b["time"] or a["covariates"] != b["covariates"]:
            continue
        starts = [k for k in a["targets"] if a["targets"][k][0] != b["targets"][k][0]]
        drives = [
            k
            for part in ("inputs", "auxiliaries")
            for k in a[part]
            if a[part][k] != b[part][k]
        ]
        if len(starts) + len(drives) != 1:
            continue
        control = i
        if starts:
            name = starts[0]
            if a["targets"][name][0] > b["targets"][name][0]:
                control = j
            kind = "initial value"
        else:
            name = drives[0]
            fixed = [
                len(set((r["inputs"] | r["auxiliaries"])[name])) == 1 for r in (a, b)
            ]
            if fixed == [False, True]:
                control = j
            kind = "signal versus constant" if any(fixed) else "signal"
        out.append(
            {"base": control, "compare": i + j - control, "name": name, "kind": kind}
        )
    return sorted(
        out,
        key=lambda p: (
            p["kind"] != "initial value",
            p["kind"] == "signal",
            p["base"],
            p["compare"],
        ),
    )


def _join(events: list[dict], forecast: dict, scores: dict, fold: str):
    """Store one display curve per unique simultaneous fit and event."""
    for i, v, s in zip(
        forecast["indices"], forecast["forecasts"], scores["events"], strict=True
    ):
        phase = "full" if fold == "full" else "omitted"
        if i != s["event"] or phase in events[i]:
            raise ValueError("Unexpected report assignment")
        curves = {}
        for p in v["arms"].values():
            slot = p["selected"]
            if slot not in curves:
                # Preserve precision for small differences between paired responses.
                curves[slot] = p["predicted"]
        events[i][phase] = {
            "fit": fold,
            "scores": s["scores"],
            "curves": curves,
            "selection": {k: p["selected"] for k, p in v["arms"].items()},
        }


def assemble(study: trials.Study, out: Path, pin: str) -> dict:
    result = ids.read(out / "scores.json", pin)
    plan = result["plan"]
    scoring.verify(study, out, plan["selection"], plan["issued"])
    fits = issue.frozen(study, selection.FITS)
    previous = ids.read(study.folder / "proposals.json", fits["offers"])
    p = ids.read(study.replay / "edges.json", audit.PARENT_SIGNS)["tasks"]
    plan_key = ids.read(out / "selected/manifest.json", plan["selection"])["plan"]
    chosen = ids.read(out / "selected/plan.json", plan_key)
    votes = ids.read(out / "readings.json", chosen["readings"])
    index, briefs, _ = study.load()
    catalog = read(study.pilot / "intake.json", index["intake"])["packets"]
    with (study.pilot / "system_scores.csv").open() as stream:
        titles = {v["code"]: v["title"] for v in csv.DictReader(stream)}
    systems = {}
    for name, summary in sorted(result["systems"].items()):
        code = summary["code"]
        brief = briefs[code]
        token = index["tasks"][code + "/full"]["intake"]
        task, rows = transfer.packet(
            study.pilot / "intake", token, catalog[token]["files"]
        )
        if task != brief.task:
            raise ValueError("Public description changed")
        events = [
            {
                "time": row["time"],
                "inputs": row["inputs"] | row["auxiliaries"],
                "observed": row["targets"],
                "id": row["trajectory_id"],
            }
            for row in rows
        ]
        display = {
            "title": titles[name],
            "events": events,
            "pairs": matched_pairs(rows),
            "keys": brief.keys,
            "text": brief.text,
            "targets": brief.task.names("targets"),
            "reading": votes["consensus"][code],
            "previous": previous["claims"][code],
            "formal": brief.clauses(),
        }
        for fold in ("A", "B", "full"):
            key = code + "/" + fold
            ratings = ids.read(
                out / "scores" / key / "events.json", summary[fold]["detail"]
            )
            decision = ids.read(
                out / "selected" / key / "selection.json", ratings["decision"]
            )
            issued = ids.read(
                out / "issued" / key / "forecasts.json", ratings["issued"]
            )
            if ratings["key"] != key or ratings["verified"] != plan["issued"]:
                raise ValueError("Different evaluated fold")
            _join(events, issued, ratings, fold)
            display[fold] = _candidates(
                study, key, brief, decision, previous["records"][code], p.get(key)
            )
            display[fold]["opportunities"] = {
                a: opportunity.explain(display[fold], display["reading"]["claims"], a)
                for a in ARMS
            }
        systems[name] = display
    entries = [r for replies in votes["replies"].values() for r in replies]
    return {
        "results": result,
        "systems": systems,
        "score_digest": pin,
        "fits": selection.FITS,
        "calls": len(entries),
        "tokens": sum(r["tokens"] for r in entries),
        "seconds": sum(r["seconds"] for r in entries),
        "behavior_replays": sum(
            x[f]["behavior_replays"]
            for x in systems.values()
            for f in ("A", "B", "full")
        ),
    }


def obstructions(data):
    """Two different failure modes for each of the original fitting pools."""
    for system, task in data["systems"].items():
        claims = task["reading"]["claims"]
        for fold in ("A", "B", "full"):
            for arm in ARMS:
                result = task[fold]["opportunities"][arm]
                for reading in ("verified", "compatible"):
                    rec = result[reading]
                    yield {
                        "system": system,
                        "fit": fold,
                        "roster": arm,
                        "standard": reading,
                        "status": rec["status"],
                        "options": rec["count"],
                        "conditions": " | ".join(
                            f"{i + 1}. {claims[i]['source']}/{claims[i]['target']} "
                            f"{claims[i]['kind']}"
                            for i in rec["blocking"]
                        ),
                        "witness_after_dropping_one_condition_in_this_set": " | ".join(
                            f"{int(i) + 1}. {slot}"
                            for i, slot in rec["witnesses"].items()
                        ),
                    }


def decisions(data):
    for system, task in data["systems"].items():
        for fold in ("A", "B", "full"):
            block = task[fold]
            for rule in RULES:
                for arm in ARMS:
                    d = block["selection"][rule][arm]
                    prior = block["selection"]["original"][arm]
                    grades = block["sets"][arm]
                    actual = data["results"]["systems"][system][fold][rule + "/" + arm]
                    yield {
                        "system": system,
                        "fit": fold,
                        "roster": arm,
                        "selector": rule,
                        "chosen": d["key"],
                        "previous": prior["key"],
                        "original_fit_nmse": prior["loss"],
                        "fit_nmse": d["loss"],
                        "event_set_nmse": actual["nmse"],
                        "events": actual["n"],
                        "primary_ode": actual["primary"],
                        "fallbacks": actual["fallbacks"],
                        "common_grade": d["common"],
                        "selector_grade": d["reading"],
                        "checks_complete": d["common_checks_complete"],
                        "changed": d["changed"],
                        "in_original_band": d["in_original_band"],
                        "blocked": len(d["blocked"]),
                        "all_vetoed": d["all_vetoed"],
                        "hypotheses": len(grades["hypotheses"]),
                        "supported_options": len(grades["supported"]),
                        "frontier": len(grades["frontier"]),
                        "seal": block["digest"],
                    }


def slots(data):
    for system, task in data["systems"].items():
        for fold in ("A", "B", "full"):
            block = task[fold]
            for arm, order in block["order"].items():
                grades = block["sets"][arm]
                options = list(order)
                if "review" in block["list"]["parent"]:
                    options.append("parent")
                for name in options:
                    model = block["list"][name]
                    reviewed = model.get("review", {})
                    kind = reviewed.get("pattern")
                    group = grades["hypotheses"].get(kind, {})
                    findings = reviewed.get("findings", [])
                    yield {
                        "system": system,
                        "fit": fold,
                        "roster": arm,
                        "slot": name,
                        "charged": name != "parent",
                        "origin": model["origin"],
                        "family": model["name"],
                        "issues": " | ".join(model["issues"]),
                        "fit_nmse": model["loss"],
                        "eligible": bool(reviewed),
                        "pattern": kind,
                        "representative": group.get("representative"),
                        "frontier": name in grades["frontier"],
                        "veto": any(v["veto"] for v in findings),
                        "supported": name in grades["supported"],
                        "tests": " | ".join(
                            f"{v['source']}/{v['target']} {v['kind']} {v['status']}"
                            for v in findings
                        ),
                        **{
                            rule: name == block["selection"][rule][arm]["key"]
                            for rule in RULES
                        },
                    }


def evidence_rows(data):
    for name, task in data["systems"].items():
        for fold in ("A", "B", "full"):
            for key, model in task[fold]["list"].items():
                if "review" not in model:
                    continue
                for source in ("findings", "earlier"):
                    for v in model["review"][source]:
                        yield {
                            "system": name,
                            "fit": fold,
                            "slot": key,
                            "reading": source,
                            "kind": v["kind"],
                            "source": v["source"],
                            "target": v["target"],
                            "quote": v["quote"],
                            "votes": len(v["seeds"]),
                            "status": v["status"],
                            "veto": v["veto"],
                            "evidence": json.dumps(
                                {
                                    k: z
                                    for k, z in v.items()
                                    if k
                                    not in {
                                        "source",
                                        "target",
                                        "kind",
                                        "quote",
                                        "seeds",
                                        "status",
                                        "veto",
                                    }
                                },
                                ensure_ascii=False,
                                sort_keys=True,
                            ),
                        }


def _assessed(record: dict, labels: set[str]) -> dict:
    """A case represents the text only when the same primary represents every part."""
    grades = record["unit_verdicts"]
    ids.exact(grades, labels)
    if not labels or any(not name.strip() for name in labels):
        raise ValueError("Missing public obligation")
    if any(v not in ("R", "U", "C", "A") for v in grades.values()):
        raise ValueError("Invalid scientific grade")
    if "A" in grades.values() and set(grades.values()) != {"A"}:
        raise ValueError("Cannot mix assessed and unassessed obligations")
    whole = next(v for v in ("A", "C", "U", "R") if v in grades.values())
    if record["whole"] != whole or not isinstance(record["note"], str):
        raise ValueError("Inconsistent review")
    return {"bullets": grades, "overall": whole, "note": record["note"]}


def attach_review(data: dict, review: dict, chain: dict) -> None:
    """Check an independently sealed ledger against every already-scored decision."""
    results = data["results"]
    if chain[ids.DIGEST] != review["metadata"]["chain"] or any(
        chain[k] != results["plan"][k] for k in ("selection", "issued")
    ):
        raise ValueError("Review refers to a different experiment")
    ids.exact(review["systems"], set(results["systems"]))
    panel = {}
    for name, summary in results["systems"].items():
        part = review["systems"][name]
        ids.exact(part, set(ARMS))
        labels = set(part[ARMS[0]][RULES[0]]["full"]["unit_verdicts"])
        panel[name] = {f: {} for f in ("A", "B", "full")}
        for arm in ARMS:
            ids.exact(part[arm], set(RULES))
            for rule in RULES:
                by_fold = part[arm][rule]
                ids.exact(by_fold, set(panel[name]))
                for fold, rec in by_fold.items():
                    task = summary["code"] + "/" + fold
                    policy = rule + "/" + arm
                    scoring_row = summary[fold][policy]
                    slot = scoring_row["selection"]
                    receipt = chain["tasks"][task]
                    if (
                        (name, arm, rule, fold, task, slot)
                        != tuple(
                            rec[k]
                            for k in (
                                "system",
                                "arm",
                                "selector",
                                "fold",
                                "task",
                                "slot",
                            )
                        )
                        or receipt["choices"][policy] != slot
                        or rec["fallback_rows"] != receipt["fallbacks"][policy]
                        or len(rec["fallback_rows"]) != scoring_row["fallbacks"]
                    ):
                        raise ValueError("Mismatched independent judgment")
                    status = _assessed(rec, labels)
                    if panel[name][fold].setdefault(slot, status) != status:
                        raise ValueError("Different verdicts for the same fit")
    data["independent"] = {"systems": panel, ids.DIGEST: review[ids.DIGEST]}


def render(data: dict):
    root = Path(__file__).parent
    page = (root / "report.html").read_text()
    js = (root / "report.js").read_text()
    if page.count("{{JS}}") != 1 or page.count("{{DATA}}") != 1:
        raise ValueError("Wrong report template")
    return page.replace("{{JS}}", js).replace("{{DATA}}", exhibit.encode(data))


def write(
    study: trials.Study, out: Path, pin: str, review: list[str] | None = None
) -> str:
    data = assemble(study, out, pin)
    if review is not None:
        directory, expected = review
        record = ids.read(Path(directory) / "judgments.json", expected)
        chain = ids.read(Path(directory) / "chain.json", record["metadata"]["chain"])
        attach_review(data, record, chain)
    for name, rows in (
        ("systems", tables.systems),
        ("events", tables.events),
        ("selections", decisions),
        ("slots", slots),
        ("claims", evidence_rows),
        ("obstructions", obstructions),
    ):
        (out / (name + ".csv")).write_text(tables.csv_text(rows(data)))
    path = out / "REPORT.html"
    path.write_text(render(data))
    return ids.sha(path)


if __name__ == "__main__":
    cli = trials.cli()
    cli.add_argument("out", type=Path)
    cli.add_argument("pin")
    cli.add_argument(
        "--review",
        nargs=2,
        metavar=("DIRECTORY", "SHA256"),
        help="Join verified judgments.json and chain.json after scoring",
    )
    a = cli.parse_args()
    print(write(trials.Study(a.pilot, a.replay, a.folder), a.out, a.pin, a.review))
