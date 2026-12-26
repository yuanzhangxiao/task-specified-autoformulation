"""Offline comparison with event curves, equations, quoted claims and receipts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.efficient_assessment import transfer
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import read
from scripts.route_replay import api

from . import equations, issue, tables, trials
from .nominate import POLICIES
from .questions import SKETCHES


def samples(v):
    """Thin precision only in the viewer. Scores retain all samples and digits."""
    return [float(f"{x:.7g}") for x in v]


def descriptions(brief, info, traces, reviews, parent, records):
    """Supply the alternatives as well as the selected models for inspection."""
    offers = {str(v["seed"]): v for v in records if v["seed"] in SKETCHES}
    models = {}
    for name, trace in traces.items():
        fit = trace["result"]
        op = trace["option"]
        proposal = offers.get(op["label"], {}).get("answer")
        rec = {
            "name": op["label"],
            "origin": op["origin"],
            "start": op["start"],
            "issues": fit["issues"],
            "loss": fit.get("loss"),
            "work": fit["work"],
        }
        if "theta" in fit:
            rec["text"] = equations.render(brief, trace, info["settings"], proposal)
        models[name] = rec
    models["parent"] = {
        "name": "common parent",
        "origin": "parent",
        "loss": info["parent_loss"],
        "issues": [],
        "text": equations.parent(brief, parent),
    }
    models["numerical_only"] = {
        "name": "numerical policy",
        "origin": "numerical_only",
        "loss": None,
        "issues": ["No admitted equation"],
    }
    for key, details in reviews["models"].items():
        models[key]["graph"] = details
    plans = []
    for v in info["proposals"]:
        proposal = offers[str(v["seed"])].get("answer", {})
        plans.append(
            v
            | {
                "hypothesis": proposal.get("hypothesis"),
                "hidden": proposal.get("hidden"),
            }
        )
    return {
        "list": models,
        "arms": reviews["arms"],
        "nominations": plans,
        "order": info["rosters"],
        "roster": {arm: info["selected"][arm] for arm in POLICIES},
    }


def assemble(study: trials.Study, pin: str):
    """Compile exclusively from the sealed study, with no evaluation loop."""
    results = ids.read(study.folder / "scores.json", pin)
    index, briefs, parents = study.load()
    protocol = results["protocol"]
    ledger = issue.frozen(study, protocol["training"])
    journal = ids.read(study.folder / "proposals.json", ledger["offers"])
    catalog = read(study.pilot / "intake.json", index["intake"])["packets"]
    with (study.pilot / "system_scores.csv").open() as stream:
        titles = {v["code"]: v["title"] for v in csv.DictReader(stream)}
    old = trials.sealed_read(study.pilot / "equations.json")["recommendations"]
    systems = {}
    for name, entry in sorted(results["systems"].items()):
        code = entry["code"]
        b = briefs[code]
        token = index["tasks"][code + "/full"]["intake"]
        _, rows = transfer.packet(
            study.pilot / "intake", token, catalog[token]["files"]
        )
        schedules = []
        for row in rows:
            schedules.append(
                {
                    "time": samples(row["time"]),
                    "inputs": {
                        k: samples(v)
                        for k, v in (row["inputs"] | row["auxiliaries"]).items()
                    },
                    "observed": {k: samples(v) for k, v in row["targets"].items()},
                    "id": row["trajectory_id"],
                }
            )
        desc = {
            "title": titles[name],
            "events": schedules,
            "targets": b.task.names("targets"),
            "text": b.text,
            "historic": old[name]["equations"]["display"],
            "receipt": code,
            "claims": journal["claims"][code],
        }
        for fold in ("full", "A", "B"):
            key = code + "/" + fold
            folder = study.folder / "fits" / key
            decision, traces = issue.read_trials(folder, ledger["tasks"][key])
            audit = ids.read(
                study.folder / "scores" / (key + ".json"), entry[fold]["details"]
            )
            batch = ids.read(
                study.folder / "issued" / key / "forecasts.json", audit["issued"]
            )
            parent = api.load_parent(
                study.replay / "parents" / key, parents[key]["parent"]
            )
            for j, e, o in zip(
                batch["indices"], batch["forecasts"], audit["events"], strict=True
            ):
                title = "full" if fold == "full" else "omitted"
                if j != o["event"] or title in schedules[j]:
                    raise ValueError("Duplicate or mismatched displayed row")
                schedules[j][title] = {
                    "fit": fold,
                    "scores": o["scores"],
                    "curves": {
                        a: {k: samples(v) for k, v in p["predicted"].items()}
                        for a, p in e["arms"].items()
                    },
                }
            desc[fold] = descriptions(
                b, decision, traces, audit["reviews"], parent, journal["records"][code]
            )
            if fold == "full":
                desc["behavior"] = audit["features"]
        systems[name] = desc
    counts = [rec for v in journal["records"].values() for rec in v]
    return {
        "systems": systems,
        "results": results,
        "pin": pin,
        "method": ledger["plan"],
        "calls": len(counts),
        "tokens": sum(i["tokens"] for i in counts),
        "seconds": sum(i["seconds"] for i in counts),
    }


def encode(data: dict):
    """Treat hypotheses and quoted text as untrusted, including script delimiters."""
    return (
        json.dumps(
            locks.plain(data), allow_nan=False, ensure_ascii=True, separators=(",", ":")
        )
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


def write(study: trials.Study, pin: str):
    data = assemble(study, pin)
    root = Path(__file__).parent
    template = (root / "review.html").read_text()
    js = (root / "review.js").read_text()
    if template.count("{{DATA}}") != 1 or template.count("{{JS}}") != 1:
        raise ValueError("Changed template blocks")
    text = template.replace("{{JS}}", js).replace("{{DATA}}", encode(data))
    dest = study.folder / "REPORT.html"
    tables.export(data, study.folder)
    dest.write_text(text)
    return ids.sha(dest)


if __name__ == "__main__":
    p = trials.cli()
    p.add_argument("pin")
    a = p.parse_args()
    print(write(trials.Study(a.pilot, a.replay, a.folder), a.pin))
