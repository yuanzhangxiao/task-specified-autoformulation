"""Export a self-contained, offline review. Model text remains inert data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.latent_predictions import signatures

from . import analysis, breadth, evidence, matched, recombine, score, supplement

TEMPLATE = Path(__file__).with_name("review.html")


def initial_review(old: dict, db: dict, panels: dict):
    """Recount every previous answer, then check the original measurements."""
    if old["mapping"] != db["mapping"]:
        raise ValueError("Different review questions")
    initial = {
        (v["role"], v["mode"], v["seed"]): v["pair"] for v in evidence.originals(db)
    }
    counts = {}
    for stage in ("submitted", "review", "feedback"):
        rows = []
        for key, group in old["prompts"].items():
            for rec in group:
                if rec["pair"] != initial[(key, rec["mode"], rec["seed"])]:
                    raise ValueError("Different original statements")
                item = rec[stage]
                pair = item["pair"]
                values = matched.result(pair)
                if values["verdict"] != item["check"]:
                    raise ValueError("Review status changed")
                rows.append({"pair": pair, "role": key, "status": "valid", **values})
        counts[stage] = matched.tally(rows) | {
            "graphs": matched.graph_trials(rows, db["mapping"], panels)
        }
    n = 0
    for k, group in old["results"].items():
        for tag, detail in group["pairs"].items():
            for split in ("train", "val"):
                if panels[k]["tests"][tag][split] != detail[split]:
                    raise ValueError("Replay differs from old measurements")
                n += 1
    return {"counts": counts, "measurements_verified": n}


def timeseries(sources: dict, links: dict, panels: dict):
    """Keep enough significant digits for the figure. Scores use full precision."""

    def series(v):
        return [float(format(x, ".8g")) for x in v]

    result = {}
    for k, link in links.items():
        info = link["role"]
        label = info["recipient"]
        target = link["item"]["target"]
        view = {
            "case": link["case"],
            "role": info,
            "extra": bool(link["extra"]),
            "tau": link["item"]["time_constant"],
            "selected": panels[k]["selected"],
        }
        for split, (_, models, obs) in sources.items():
            rows = obs[link["case"]]
            traces = {
                name: record["fitted"]["curves"] for name, record in models[k].items()
            }
            view[split] = {
                "scores": {
                    n: {
                        field: v.get(field)
                        for field in ("nmse", "params", "warnings", "targets", "gap")
                    }
                    for n, v in panels[k]["metrics"][split].items()
                },
                "events": [
                    {
                        "label": row["trajectory_id"],
                        "x": series(row["time"]),
                        "observed": series(row["targets"][label]),
                        "curves": {
                            n: series(events[j][target])
                            for n, events in traces.items()
                            if events
                        },
                    }
                    for j, row in enumerate(rows)
                ],
            }
        result[k] = view
    return result


def assemble(
    folder: Path,
    prev: Path,
    pin: str,
    old_review: str,
    matched_pin: str | None,
    balance_pin: str | None = None,
):
    db, dec, report = analysis.read(folder, pin)
    plan, plan_method, links, sources, _ = score.load(
        folder, prev, report["issued"], report["previous_forecast"]
    )
    if plan != dec:
        raise ValueError("Different training decisions")
    review = ids.read(prev / "review/clarified.json", old_review)
    old = initial_review(review, db, report["rows"])
    keys = {s["role"]: links[k]["role"] for k, s in dec["rows"].items()}
    extra = {}
    if db["answers"]:
        replies = ids.read(folder.parent / "family.json", db["answers"])
        if replies["plan"] != db["plan"]:
            raise ValueError("Unexpected family answers")
        extra["answers"] = replies["answers"]
    if matched_pin:
        cache = ids.read(folder.parent / "matched.json", matched_pin)
        if cache["source"] != ids.sha(Path(matched.__file__)):
            raise ValueError("Comparison changed")
        extra["counts"] = cache["counts"]
        extra["transfer"] = analysis.transfer(db, cache["rows"])
        extra["proposals"] = cache["rows"]
        extra["recombined"] = recombine.compare(cache["rows"])
    graphs = timeseries(sources, links, report["rows"])
    if balance_pin:
        extra["balance"] = supplement.include(
            folder.parent, prev, balance_pin, db, plan_method, links, graphs
        )
    if matched_pin:
        extra["breadth"] = breadth.study(db, extra["proposals"], extra.get("balance"))
    return {
        "identities": {
            "scores": pin,
            "review": old_review,
            "comparison": matched_pin,
            "balance": balance_pin,
            "analyses": [
                ids.sha(Path(m.__file__))
                for m in (supplement, recombine, analysis, breadth)
            ],
            "template": ids.sha(TEMPLATE),
            "export": ids.sha(Path(__file__)),
        },
        "old": old,
        "roles": keys,
        "links": db["mapping"],
        "summary": analysis.characterize(db, dec, report),
        "slots": db["slots"],
        "names": list(signatures.OPERATORS),
        "library": db["library"],
        "plateau": {
            k: supplement.plateau(v)
            for k, v in (
                db["library"] | extra.get("balance", {}).get("library", {})
            ).items()
        },
        "graph_offers": db["roles"],
        "graphs": graphs,
        "measurements": graph_tests(dec, report),
        **extra,
    }


def graph_tests(dec: dict, report: dict):
    """Show the exact test selected from the original pair on each graph."""
    results = []
    for k, row in dec["rows"].items():
        for arm, values in row["members"].items():
            for m in values:
                tag = m.get("tag")
                if tag:
                    results.append(
                        {"graph": k, "arm": arm, **m, **report["rows"][k]["tests"][tag]}
                    )
    return results


def render(data: dict, template: str) -> str:
    """No executable interpolation. Do not trust any prompt or model string."""
    if template.count("__PAYLOAD__") != 1:
        raise ValueError("Expected one data slot")
    safe = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    for c in "<>&":
        safe = safe.replace(c, f"\\u{ord(c):04x}")
    return template.replace("__PAYLOAD__", safe)


def run(
    folder: Path,
    prev: Path,
    dest: Path,
    pin: str,
    review: str,
    comparison: str | None,
    balance: str | None = None,
):
    data = assemble(folder, prev, pin, review, comparison, balance)
    with _lock(dest):
        html = render(data, TEMPLATE.read_text())
        artifact = dest / "REPORT.html"
        if artifact.is_symlink() or (
            artifact.exists() and artifact.read_text() != html
        ):
            raise ValueError("Different report in destination")
        if not artifact.exists():
            temp = dest / "report.partial"
            if temp.is_symlink():
                raise ValueError("Linked partial")
            temp.write_text(html)
            temp.replace(artifact)
        return ids.write(
            dest / "receipt.json",
            {
                "inputs": data["identities"],
                "html": ids.sha(artifact),
                "equations": len(data["library"]),
                "nonlinear_laws": len(data.get("balance", {}).get("library", {})),
                "graphs": len(data["graphs"]),
            },
        )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("scores")
    p.add_argument("review")
    p.add_argument("--comparison")
    p.add_argument("--balance")
    a = p.parse_args()
    print(
        run(a.folder, a.previous, a.dest, a.scores, a.review, a.comparison, a.balance)
    )
