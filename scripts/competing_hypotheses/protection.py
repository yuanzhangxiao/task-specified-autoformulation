"""Prospectively retain admissible earlier fits during a shared-cause edit."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import freeze
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export
from scripts.pathway_assessment.public import public_code

from . import grammar, numerics, public, recheck, selection
from .projection import Project


def winner(old: dict | None, new: dict | None) -> dict:
    """Choose by fitting error. A separate schedule check uses no measured responses."""
    if any(item and item["warnings"] for item in (old, new)):
        raise ValueError("Ineligible fit")
    if old is None and new is None:
        return {"fit": None, "screen": None}
    improve = old is None or (
        new is not None
        and new["error"] < old["error"] - selection.TIE * max(1.0, old["error"])
    )
    key = "new" if improve else "old"
    show = key
    if improve and new["omitted_warnings"] and old and not old["omitted_warnings"]:
        show = "old"
    return {"fit": key, "screen": show}


def decisions(fits: dict) -> dict:
    """Apply identical decisions on each side across the same two rosters."""
    result = {}
    for name in ("deletion_domain", "expanded_domain"):
        items = {}
        for k, v in fits.items():
            arm = v["arms"][name]
            items[k] = {"compliant": arm["parent"]} | {
                r: x["rival"] for r, x in arm["against"].items()
            }
        choices = {}
        for rule in items["old"]:
            by_tag = {k: v[rule] for k, v in items.items() if v[rule]}
            pair = {k: fits[k]["selected"][tag] for k, tag in by_tag.items()}
            choices[rule] = {"tags": by_tag, **winner(pair.get("old"), pair.get("new"))}
        result[name] = choices
    return result


def fit_both(
    p: grammar.Program, f: numerics.Fold, q: grammar.Program, g: numerics.Fold
) -> dict:
    """Unaltered first fit followed by sign projection for triggered refits."""
    saved = {"old": selection.select(p, f)}
    solver = Project()
    if g.extra:
        saved["new"] = recheck.matched(q, replace(g, project=solver))
        if saved["new"]["trials"] != saved["old"]["trials"]:
            raise ArithmeticError("Changed trial budget")
    return {
        "fits": saved,
        "choices": decisions(saved),
        "projection_calls_including_replay": dict(solver.counts),
    }


def score(pair: dict, rows: list[dict]) -> dict:
    """No reselection. Keep every domain violation, even after the forecast check."""
    return dict(
        pair,
        fits={name: public.score(saved, rows) for name, saved in pair["fits"].items()},
    )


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
                "projection",
                "protection",
            )
        ),
    )
    cfg = {"method": pin, "name": "protected_shared_history_v1", "smoke": smoke}
    with _lock(root):
        plan = locks.pin(root, cfg, public_code(local))
        tasks = {}
        for i, (key, item) in enumerate(sorted(version["tasks"].items())):
            task, rows = public.packet(compiled, key, item)
            p = grammar.compile_program(task)
            rounds = []
            for j in range(2):
                f = numerics.split(task, rows, j)
                q, g, info = recheck.prepare(p, f, rows[j::2])
                saved = locks.stage(
                    root, f"pair_{i:03d}_{j}", plan, partial(fit_both, p, f, q, g)
                )
                rounds.append(dict(saved, added=info["added"]))
            tasks[key] = [score(s, rows) for s in rounds]
            if smoke:
                break
        digest = export(
            root / "results.json", {"plan": plan, "config": cfg, "tasks": tasks}
        )
        attempts = [f["fits"]["new"] for t in tasks.values() for f in t if f["added"]]
        return {
            "plan": plan,
            "digest": digest,
            "tasks": len(tasks),
            "edited_folds": len(attempts),
            "new_trials": sum(x["trials"] for x in attempts),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("method", type=Path)
    parser.add_argument("pin")
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
