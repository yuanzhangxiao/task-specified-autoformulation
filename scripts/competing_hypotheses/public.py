"""Construct and test rival explanations on verified public training tasks.

Select and commit both sets of predictions before evaluating their omitted
events. All scores are descriptive checks of predictive consequences.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research import formal_task
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import freeze
from scripts.graph_release import locks, release
from scripts.ordered_assessment.storage import export
from scripts.pathway_assessment.public import public_code

from .activity import probe
from .generation import comparisons
from .grammar import Program, compile_program
from .numerics import split
from .overlap import forced_by
from .selection import TIE, select


def packet(compiled: Path, key: str, item: dict) -> tuple[formal_task.Task, list[dict]]:
    """The old release supplies input digests. Never read any of its equations."""
    if Path(key).name != key or key in {"", ".", ".."}:
        raise ValueError("Invalid public identifier")
    prompt, rows = release.packet(compiled / key)
    task = formal_task.decode(prompt, rows)
    if (
        content_hash(rows) != item["training"]
        or task.model_dump(mode="json") != item["binding"]["formal"]
        or prompt.splitlines()[1] != item["document"]
    ):
        raise ValueError("Changed training data or public interpretation")
    return task, rows


def coverage(program: Program) -> dict:
    """Structural information is fixed before examining the data."""
    reports = {}
    for branch, group in (
        ("deletion", [h for h in program.bank if h.base]),
        ("expanded", program.bank),
    ):
        comp = comparisons(group, program.requirements)
        reports[branch] = {
            "total": len(group),
            "patterns": len({h.fails for h in group}),
            "compliant": len(comp["entire"]["compliant"]),
            "contrasts": {
                k: {
                    "status": c["status"],
                    "companions": c["companions"],
                    "alternatives": len(c["rivals"]),
                }
                for k, c in comp.items()
            },
        }
    by_rule = {}
    for r in program.requirements:
        premises = forced_by(r, program.requirements)
        if premises and any(
            r.key in h.fails and not h.fails.intersection(premises)
            for h in program.bank
        ):
            raise AssertionError(
                "Reachability implication contradicted by generated hypothesis"
            )
        by_rule[r.key] = {
            "facts": sorted(r.facts),
            "forbid": r.forbid,
            "semantic": r.extra_semantics,
            "implied_by": premises,
        }
    return {
        "axes": [asdict(x) for x in program.axes],
        "requirements": by_rule,
        "arms": reports,
    }


def score(saved: dict, rows: list[dict]) -> dict:
    """Only score forecasts saved by the fitting phase. Keep event-level losses."""
    events = [r["trajectory_id"] for r in rows]
    fit, omit = saved["fit"], saved["omitted"]
    if (
        len(events) != len(set(events))
        or set(fit) & set(omit)
        or len(fit) + len(omit) != len(events)
        or [k for k in events if k not in fit] != omit
        or [k for k in events if k not in omit] != fit
    ):
        raise ValueError("Changed omitted event set or order")
    truth = {
        y: np.array(
            [r["targets"][y][1:] for r in rows if r["trajectory_id"] in omit], float
        )
        for y in saved["scales"]
    }
    results = {}
    for tag, item in saved["selected"].items():
        if set(item["forecast"]) != set(truth):
            raise ValueError("Missing target")
        losses = {}
        for y, v in truth.items():
            pred = np.asarray(item["forecast"][y], float)
            if (
                pred.shape != v.shape
                or not np.isfinite(pred).all()
                or not np.isfinite(v).all()
            ):
                raise ValueError("Changed dimensions or nonfinite evaluation")
            losses[y] = np.mean(((pred - v) / saved["scales"][y]) ** 2, axis=1).tolist()
        results[tag] = {
            **{k: v for k, v in item.items() if k != "forecast"},
            "events": losses,
            "score": float(np.mean(list(losses.values()))),
        }
    return dict(saved, selected=results)


def contrast(folds: Sequence[dict], arm: str, claim: str, which: str) -> dict | None:
    """Aggregate the held-fold comparisons only if both sides were selected."""
    pairs = []
    for f in folds:
        choices = f["arms"][arm]
        tags = [choices["parent"], choices["against"][claim][which]]
        if None in tags:
            return None
        pairs.append([f["selected"][t] for t in tags])
    a, b = np.array([[x["score"] for x in pair] for pair in pairs]).T
    c, d = np.array([[x["error"] for x in pair] for pair in pairs]).T
    tolerance = TIE * np.maximum(1, np.maximum(a, b))
    return {
        "fitting": float(c.mean()),
        "rival_fitting": float(d.mean()),
        "compliant": float(a.mean()),
        "rival": float(b.mean()),
        "difference": float((b - a).mean()),
        "both_folds_favor_same_side": bool(
            np.all(b - a > tolerance) or np.all(a - b > tolerance)
        ),
        "warnings": any(
            x["warnings"] or x["omitted_warnings"] for pair in pairs for x in pair
        ),
        "deficient": any(
            x["rank"] < len(x["coefficients"]) for pair in pairs for x in pair
        ),
    }


def task_result(
    root: Path, plan: str, i: int, task: formal_task.Task, rows: list[dict]
) -> dict:
    program = compile_program(task)
    structure = coverage(program)
    selection = []
    for j in range(2):
        data = split(task, rows, j)
        saved = locks.stage(
            root, f"fit_{i:03d}_{j}", plan, partial(select, program, data)
        )
        activity = locks.stage(
            root, f"probe_{i:03d}_{j}", plan, partial(probe, program, data, saved)
        )
        selection.append({**saved, "input_checks": activity})
    folds = [score(a, rows) for a in selection]
    reports = {
        arm: {
            key: {
                mode: contrast(folds, arm, key, mode) for mode in ("rival", "closest")
            }
            for key in detail["against"]
        }
        for arm, detail in folds[0]["arms"].items()
    }
    return {
        "task": task.model_dump(mode="json"),
        "structure": structure,
        "folds": folds,
        "scores": reports,
        "assessment": {
            "status": "unresolved",
            "probability": None,
            "scope": "Finite rival forecast comparison on public training events",
            "reasons": [
                "no_declared_observation_law",
                "no_independent_assessment_sample",
            ],
        },
    }


def run(
    compiled: Path, method: Path, pin: str, root: Path, *, smoke: bool = False
) -> dict:
    version = freeze.load(method, pin)
    local = (
        "graph_release/causal_assess",
        "graph_release/topology",
        "pathway_assessment/specification",
        "pathway_assessment/public",
        *(
            "competing_hypotheses/" + n
            for n in (
                "__init__",
                "activity",
                "public",
                "selection",
                "routes",
                "numerics",
                "process",
                "generation",
                "lag",
                "grammar",
                "overlap",
            )
        ),
    )
    settings = {"method": pin, "name": "automatic_rivals_public_v1", "smoke": smoke}
    with _lock(root):
        plan = locks.pin(root, settings, public_code(local))
        records = {}
        for i, (k, item) in enumerate(sorted(version["tasks"].items())):
            task, rows = packet(compiled, k, item)
            records[k] = task_result(root, plan, i, task, rows)
            if smoke:
                break
        digest = export(
            root / "results.json", {"plan": plan, "config": settings, "tasks": records}
        )
        return {
            "plan": plan,
            "digest": digest,
            "tasks": len(records),
            "trials": sum(f["trials"] for r in records.values() for f in r["folds"]),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compiled", type=Path)
    p.add_argument("method", type=Path)
    p.add_argument("pin")
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    print(json.dumps(run(a.compiled, a.method, a.pin, a.root, smoke=a.smoke), indent=2))
