"""Judge competing completion procedures on whole events within training."""

from __future__ import annotations

from dataclasses import asdict
from math import fsum
from pathlib import Path

import numpy as np

from scripts.discovery_llm import protocol as wire
from scripts.feedback_paths.integrate import inputs
from scripts.feedback_paths.issue import schedule_only
from scripts.function_revision.screen import margin
from scripts.graph_release import locks
from scripts.information_revision import serve
from scripts.information_revision.intervals import Intervals
from scripts.joint_construction.deploy import constant
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import backup, menu

from . import blocks, review, search, trace
from .offers import CONTINUE, CONTROL, REPLACE

BASE = "joint_fine"
ARMS = (BASE, "continuation", "rebuild", "pool", "crossfit")


def predictions(t, choices, questions):
    """No held observation arrays enter this interface."""
    schedule_only(t.brief, questions)
    output = {}
    for key, v in choices.items():
        item = {
            "primary": backup.name(v),
            "mode": "combined",
            "selected": v,
            "supported": False,
            "alternatives": [],
        }
        if v is None:
            output[key] = [
                {"values": constant(q, t.brief), "failed": ["no_fit"]}
                for q in questions
            ]
            continue
        responses = [serve.answer(t, item, q)[0] for q in questions]
        output[key] = [
            {"values": x["curve"]["targets"], "failed": x["issues"]} for x in responses
        ]
    return output


def measure(t, indices, rows, forecasts):
    """Compare actual predictions to the omitted trajectories in complement units."""
    stats = {}
    for k, curves in forecasts.items():
        levels = []
        for i, result in zip(indices, curves, strict=True):
            values = result["values"]
            truth = rows[i]["targets"]
            error = {}
            for name, sd in t.data.info["sd"].items():
                if values[name][0] != truth[name][0] or len(values[name]) != len(
                    truth[name]
                ):
                    raise ValueError("Misaligned held trajectory")
                residual = (np.array(values[name][1:]) - truth[name][1:]) / sd
                error[name] = float(np.mean(residual**2))
            levels.append(
                {
                    "index": i,
                    "loss": fsum(error.values()) / len(error),
                    "targets": error,
                    "failures": result["failed"],
                }
            )
        stats[k] = {
            "events": levels,
            "mean": fsum(v["loss"] for v in levels) / len(levels),
            "failed": sum(bool(v["failures"]) for v in levels),
        }
    return stats


def predictive(folds):
    """Abstain on missing intervention evidence and any failed challenger prediction."""
    if len(folds) != 3 or not all(row.get("comparable") for row in folds):
        return {}, {"reason": "insufficient_groups"}
    summary = {}
    for name in search.KINDS:
        entries = [v["scores"][name] for v in folds]
        errors = [q["loss"] for f in entries for q in f["events"]]
        summary[name] = {
            "means": [s["mean"] for s in entries],
            "failures": sum(s["failed"] for s in entries),
            "score": fsum(errors) / len(errors),
        }
    baseline = summary[CONTROL]
    eligible = {}
    for name, v in summary.items():
        wins = sum(
            b - a > 1e-12 for a, b in zip(v["means"], baseline["means"], strict=True)
        )
        v["wins"] = wins
        if (
            name != CONTROL
            and not v["failures"]
            and wins >= 2
            and baseline["score"] - v["score"] > margin(baseline["score"])
        ):
            eligible[name] = v["score"]
    return eligible, summary


def decide(p: Problem, full: dict, cv: dict):
    follow = full[CONTINUE]
    options = [v for k, v in full.items() if v is not None and k in REPLACE]
    all_points = options + ([follow] if follow else [])
    return {
        BASE: None,
        "continuation": follow,
        "rebuild": search.pick(p, options),
        "pool": search.pick(p, all_points),
        "crossfit": search.pick(
            p, [q for q in all_points if q["source"] in cv], criterion=cv
        ),
    }


def _complement(p, split, structure, folder, cache, method, verify):
    try:
        part = blocks.complement(p, split)
    except (ValueError, ArithmeticError) as exc:
        return {"comparable": False, "unavailable": type(exc).__name__}
    chosen, fit = search.train(part, structure, folder, cache, method, verify=verify)
    questions = [inputs(p.data.rows[k]) for k in split.omit]
    guesses = predictions(part.data, chosen, questions)
    receipt = wire.save(
        folder / "omitted.json",
        {"fit": fit["result"], "inputs": questions, "forecasts": guesses},
        verify=verify,
    )
    scores = measure(part.data, split.omit, p.data.rows, guesses)
    return fit | {"forecasts": receipt, "scores": scores}


def compare(
    p: Problem, base: dict, folder: Path, cache: Path, method: str, *, verify=False
):
    """One decision per training assignment. No other assignment is consulted."""
    prior = base["selected"]
    backup.verify(base)
    if base["supported"] != menu.supported(p, prior):
        raise ValueError("Changed interpretation")
    ev = Intervals(p.data)
    status, finding = trace.eligibility(ev, prior)
    answer = dict.fromkeys(ARMS, base)
    data = {
        "incumbent": wire.digest(base),
        "action": status,
        "diagnosis": finding and finding.record(),
        "work": search.totals([]),
    }
    if status == "complete":
        splits = blocks.assignment(p.data)
        reg = wire.save(
            folder / "splits.json",
            locks.plain(
                {"entry": data, "method": method, "splits": [asdict(s) for s in splits]}
            ),
            verify=verify,
        )
        # No full fitted coefficient, scale, focus or winner enters these refits.
        folds = [
            _complement(
                p, s, prior["model"], folder / f"fold-{j}", cache, method, verify
            )
            for j, s in enumerate(splits)
        ]
        eligible, summary = predictive(folds)
        chosen, full = search.train(
            p,
            prior["model"],
            folder / "full",
            cache,
            method,
            incumbent=prior,
            verify=verify,
        )
        selected = decide(p, chosen, eligible)
        answer = {k: review.package(p, base, v) for k, v in selected.items()}
        data.update(
            registration=reg,
            folds=folds,
            full=full,
            comparison=summary,
            eligible=eligible,
            work=search.totals([v["work"] for v in [full, *folds] if "work" in v]),
        )
    data.update(
        winners={
            k: {"method": m["selected"]["source"], "slot": m["selected"]["slot"]}
            if m is not base
            else None
            for k, m in answer.items()
        }
    )
    return answer, locks.plain(data)
