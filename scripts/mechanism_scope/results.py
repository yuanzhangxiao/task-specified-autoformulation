"""Score all preset comparisons only after the lock and the repeated predictions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import (
    decide,
    diagnostics,
    panel,
    report,
    training,
    validation_packet,
)
from scripts.process_evidence import review as display

from . import comparison, evaluation, reading, refit, review

PREVIOUS = "8ce8daf4ee23d7967ee84c00c7a6ac5c929a5060eeecaacddf89c86fcd5cc5be"
PRIMARY = ("previous_control", "previous_revision", "strict", *comparison.GROUPS)


def rollups(arms: dict, events: list[dict], checks: dict) -> dict:
    """Count every scheduled forecast once, including operational fallbacks."""
    if {r["policy"] for r in events} != arms.keys():
        raise ValueError("Forecast arms differ")
    table = {}
    for name, c in arms.items():
        rows = [e for e in events if e["policy"] == name]
        stats = [event[c["key"]] for event in checks.values()]
        errors = [r["max_sd"] for data in stats if data for r in data.values()]
        if (
            len(rows) != len(checks)
            or not rows
            or {e["slot"] for e in rows} != checks.keys()
            or any(e["model"] != c["key"] for e in rows)
        ):
            raise ValueError("Incomplete or unverified events")
        table[name] = c | {
            "validation": fmean(e["validation_nmse"] for e in rows),
            "fallbacks": sum(e["fallback"] for e in rows),
            "solver_count": sum(data is not None for data in stats),
            "solver_max": max(errors, default=None),
        }
    return table


def summary(rows):
    """Use equal weight per system, and the same denominator for every arm."""
    if not rows or len({s["key"] for s in rows}) != len(rows):
        raise ValueError("Empty or duplicated cohort")
    for system in rows:
        counts = {
            sum(row["attempts"] for row in system["charges"][g].values())
            for g in comparison.GROUPS
        }
        if counts != {len(system["assignments"])}:
            raise ValueError("Unmatched fitting schedule")
    out = {}
    for g in PRIMARY:
        parts = [s["table"][g + "/primary"] for s in rows]
        out[g] = {
            "n": len(parts),
            "supported": sum(m["supported"] for m in parts),
            "training": (
                fmean(v["loss"] for v in parts)
                if all(v["loss"] is not None for v in parts)
                else None
            ),
            "mean": fmean(v["validation"] for v in parts),
            "median": median(v["validation"] for v in parts),
            "fallbacks": sum(v["fallbacks"] for v in parts),
            "same_as_previous": sum(
                s["table"][g + "/primary"]["key"]
                == s["table"]["previous_revision/primary"]["key"]
                for s in rows
            ),
        }
        if g in comparison.GROUPS:
            out[g]["work"] = {
                k: sum(r[k] for s in rows for r in s["charges"][g].values())
                for k in ("attempts", "eligible", "calls", "audits")
            }
            out[g]["systems_with_supported_choice"] = sum(
                bool(s["pool"][g]["supported"]) for s in rows
            )
            out[g]["switched"] = sum(
                s["table"][g + "/primary"]["key"] != s["table"][g + "/reference"]["key"]
                for s in rows
            )
    return out


def _read(root, book, k, group, file):
    return ids.read(root / group / k / (file + ".json"), book["tasks"][k])


def checked(src, score, solver, mask):
    root = src.root
    spec = ids.read(root / "scores/manifest.json", score)
    book = ids.read(root / "lock.json", spec["lock"])
    models, tickets = evaluation.inputs(src, spec["lock"], spec["requests"])
    predictions = ids.read(root / "predictions/manifest.json", spec["predictions"])
    ids.read(
        root / "predictions/replay.json",
        ids.content_hash({"lock": spec["lock"], "predictions": spec["predictions"]}),
    )
    tested = ids.read(root / "independent/manifest.json", solver)
    hidden = ids.read(root / "masked.json", mask)
    if (
        hidden["selection"] != book["selection"]
        or tested["predictions"] != spec["predictions"]
        or predictions["lock"] != spec["lock"]
        or predictions["request"] != spec["requests"]
        or not all(
            d["tasks"].keys() == models.keys()
            for d in (book, spec, predictions, tested, hidden)
        )
    ):
        raise ValueError("Mixed forecast or verification rosters")
    return spec, book, models, tickets, predictions, tested, hidden


def inventory(src, key, b, item, held):
    """Reconstruct complete equations and training curves by opaque label."""
    earlier = review.restored(src.root, key)
    if item["previous"] != earlier[ids.DIGEST]:
        raise ValueError("Lost previous decisions")
    ids_for, docs, curves = display.equation_set(src, key, b, item)
    targets = src.original.training(key, b, item["parent"])[2]["rows"]
    series = [
        {
            "name": r["trajectory_id"],
            "clock": r["time"],
            "inputs": r["inputs"],
            "measurements": r["targets"],
            "models": {name: curves[tag][i] for name, tag in ids_for.items()},
        }
        for i, r in enumerate(targets)
    ]
    if not series or any(len(curves[k]) != len(series) for k in curves):
        raise ValueError("Missing training events")
    models = {}
    covered = item["scope"]["coverage"]["cited_all_bullets"]
    old_coverage = earlier["reading"]["coverage"]["cited_all_bullets"]
    for name, tag in ids_for.items():
        fit = item["models"][name]
        loss = fmean(
            fmean(
                diagnostics.loss(
                    r["measurements"], r["models"][name], item["settings"]["sd"]
                ).values()
            )
            for r in series
        )
        if abs(loss - fit["loss"]) > max(1e-12, 1e-8 * fit["loss"]):
            raise ValueError("Training loss not reproduced")
        old = earlier["models"][name]
        models[name] = {
            "label": tag,
            "loss": fit["loss"],
            "equation": docs["equations"][tag],
            "current": decide.label(panel.candidate(fit), covered),
            "previous": decide.label(panel.candidate(old["process"]), old_coverage),
            "strict": decide.label(panel.candidate(old["strict"]), old_coverage),
            "evidence": fit["findings"] + item["hypotheses"][name],
            "earlier_checks": old["process"]["findings"],
        }
    for event in held:
        if set(event["models"]) - models.keys() - {"numerical_only"}:
            raise ValueError("Unknown issued model")
    return targets, series, models, earlier


def assemble(src, inputs, previous, k):
    meta, book, models, queries, predictions, verification, masked = inputs
    root = src.root
    b, item = models[k]
    served = _read(root, predictions, k, "predictions", "curves")
    scored = _read(root, meta, k, "scores", "results")
    check = _read(root, verification, k, "independent", "check")
    old = _read(root.parent / reading.SOURCES, previous, k, "scores", "results")
    ticket = queries[k]
    if not (
        k == served["key"] == scored["key"] == check["key"] == old["key"]
        and served["request"] == ticket[ids.DIGEST]
        and scored["request"] == meta["requests"]
        and served["lock"] == scored["lock"] == meta["lock"]
        and scored["predictions"] == meta["predictions"] == check["predictions"]
        and check["events"].keys() == served["responses"].keys()
        and masked["tasks"][k]["candidates"] == len(item["models"])
        and old["truth"] == scored["truth"]
    ):
        raise ValueError("Incomparable predictions or tasks")
    for g, name in comparison.PREVIOUS.items():
        if scored["scores"][g + "/primary"] != old["scores"][name + "/primary"]:
            raise ValueError("Different historical forecast scores")
    request = ticket["request"]
    validation_packet.check_answers(request, scored["truth"])
    validation_packet.check_predictions(
        request, served["responses"], sorted(item["choices"])
    )
    held = report.traces(request, scored["truth"], served["responses"])
    targets, series, docs, earlier = inventory(src, k, b, item, held)
    system = book["tasks"][k]["system"]
    events = diagnostics.events(
        system,
        item | {"coverage": item["scope"]["coverage"]},
        targets,
        request,
        scored,
        served["responses"],
    )
    for e in events:
        if e["policy"].split("/")[0] in comparison.PREVIOUS:
            e["cited_all"] = earlier["reading"]["coverage"]["cited_all_bullets"]
    table = rollups(item["choices"], events, check["events"])
    pool = {}
    for group, result in item["groups"].items():
        qualified = result["qualified"]
        pool[group] = {
            "decision": result["decision"],
            "qualified": len(qualified),
            "band": len(result["band"]),
            "supported": len(result["supported"]),
            "in_band": len(result["checklist_in_band"]),
            "previous": sum(
                panel.candidate(earlier["models"][s]["process"]).grade("protected")
                == "supported"
                and earlier["reading"]["coverage"]["cited_all_bullets"]
                for s in qualified
            ),
        }
    return {
        "system": system,
        "key": k,
        "aliases": b.keys,
        "targets": list(item["settings"]["sd"]),
        "scale": item["settings"]["sd"],
        "settings": item["settings"],
        "scope": item["scope"],
        "votes": dict(
            Counter(
                x["role"]
                for x in item["scope"]["clauses"]
                if x["origin"] == "nominated"
            )
        ),
        "charges": item["charges"],
        "assignments": item["assignments"],
        "eligible": len(item["models"]),
        "pool": pool,
        "trials": docs,
        "table": table,
        "events": events,
        "validation": held,
        "training": series,
    }


def run(base, folder, score, solver, mask):
    src = training.Sources.at(base, folder)
    sources = checked(src, score, solver, mask)
    previous = ids.read(base / reading.SOURCES / "scores/manifest.json", PREVIOUS)
    systems = sorted(
        [assemble(src, sources, previous, k) for k in sources[2]],
        key=lambda row: row["system"],
    )
    data = locks.plain(
        {
            "scores": score,
            "solver": solver,
            "mask": mask,
            "training": refit.MATCHED,
            "previous": PREVIOUS,
            "lock": sources[0]["lock"],
            "selection": sources[1]["selection"],
            "code": ids.sha(Path(__file__)),
            "summary": summary(systems),
            "systems": systems,
        }
    )
    return ids.write(folder / "comparison.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("score")
    p.add_argument("solver")
    p.add_argument("mask")
    a = p.parse_args()
    result = run(a.base, a.folder, a.score, a.solver, a.mask)
    print(result[ids.DIGEST])
    for name, r in result["summary"].items():
        print(name, r["supported"], r["mean"])
