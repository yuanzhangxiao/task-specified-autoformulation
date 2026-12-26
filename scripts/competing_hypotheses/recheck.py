"""One shared, observation-triggered revision across rival families.

No test or validation port. Work from the same public task digests as
the assessment. Select with fitting halves and commit predictions before
evaluating the other halves. Never turn the comparison into a posterior.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import freeze
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export
from scripts.pathway_assessment.public import public_code

from . import bounds, grammar, numerics, public, shared
from .activity import probe
from .selection import select


def prepare(
    p: grammar.Program, f: numerics.Fold, fit: list[dict]
) -> tuple[grammar.Program, numerics.Fold, dict]:
    """Only accept events belonging to this fold. Audit what could change."""
    expected = [s for j, s in enumerate(f.events) if f.fit[j]]
    if f.task != p.task or [r["trajectory_id"] for r in fit] != expected:
        raise ValueError("Expected only this fitting half in its recorded order")
    ports, audit = shared.additions(p, fit)
    q = shared.edited(p, ports)
    if public.coverage(q) != public.coverage(p):
        raise ValueError("Edited roster changed a comparison")
    changes = Counter(
        "violating" if new.fails else "compliant"
        for old, new in zip(p.bank, q.bank, strict=True)
        if old.graph != new.graph
    )
    meta = {"added": sorted(ports), "audit": audit, "changed": dict(changes)}
    return q, replace(f, extra=ports, _memo={}, _filtered={}), meta


def matched(p: grammar.Program, f: numerics.Fold) -> dict:
    """Check selected numerical terms against their edited graphs."""
    saved = select(p, f)
    graphs = {h.key: h.graph for h in p.bank}
    for item in saved["selected"].values():
        g = graphs[item["key"]]
        states = {s for s in g.states if s.startswith("@history/")}
        implemented = {
            s.removeprefix("regulator/").rsplit("/", 1)[0]
            for s in item["coefficients"]
            if "@history/" in s
        }
        if states != implemented:
            raise ArithmeticError("Mismatch between added states and fitted terms")
    return saved


def experiment(
    root: Path, plan: str, i: int, p: grammar.Program, rows: list[dict]
) -> dict:
    """Cross-fit with fresh inputs. All trigger decisions use fitting rows only."""
    records = []
    designs = []
    for j in range(2):
        fold = numerics.split(p.task, rows, j)
        q, f, meta = prepare(p, fold, rows[j::2])
        tag = f"{i:03d}_{j}"
        saved = locks.stage(root, f"fit_{tag}", plan, partial(matched, q, f))
        activity = locks.stage(root, f"probe_{tag}", plan, partial(probe, q, f, saved))
        records.append({**saved, "input_checks": activity, "edit": meta})
        designs.append(q)
    scores = [public.score(a, rows) for a in records]
    for q, fold in zip(designs, scores, strict=True):
        if not fold["edit"]["added"]:
            continue
        # Descriptive only. This includes both halves and must follow selection.
        all_bounds = bounds.frontier(q, rows)
        fold["edit"]["after"] = all_bounds["panels"]["expanded"]["entire"]
        fold["edit"]["selected_floors"] = {
            key: all_bounds["limits"][item["key"]]
            for key, item in fold["selected"].items()
        }
    return {
        "folds": scores,
        "scores": {
            a: {k: public.contrast(scores, a, k, "rival") for k in info["against"]}
            for a, info in scores[0]["arms"].items()
        },
        "assessment": "exploratory_only",
    }


def run(
    compiled: Path, method: Path, pin: str, root: Path, *, smoke: bool = False
) -> dict:
    version = freeze.load(method, pin)
    local = (
        "graph_release/causal_assess",
        "graph_release/topology",
        "graph_release/contrasts",
        "pathway_assessment/crossing",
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
                "bounds",
                "shared",
                "recheck",
            )
        ),
    )
    cfg = {"method": pin, "name": "shared_history_v1", "smoke": smoke}
    with _lock(root):
        plan = locks.pin(root, cfg, public_code(local))
        tasks = {}
        for i, (key, item) in enumerate(sorted(version["tasks"].items())):
            task, rows = public.packet(compiled, key, item)
            tasks[key] = experiment(root, plan, i, grammar.compile_program(task), rows)
            if smoke:
                break
        digest = export(
            root / "results.json", {"plan": plan, "config": cfg, "tasks": tasks}
        )
        folds = [s for t in tasks.values() for s in t["folds"]]
        return {
            "plan": plan,
            "digest": digest,
            "tasks": len(tasks),
            "trials": sum(f["trials"] for f in folds),
            "edited": sum(bool(f["edit"]["added"]) for f in folds),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("method", type=Path)
    parser.add_argument("pin")
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
