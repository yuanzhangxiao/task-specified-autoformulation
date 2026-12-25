"""Audit specification coverage and numerical sensitivity in a frozen release.

This command never imputes measurement error from the fitting residuals or
assigns a posterior probability to the one selected model.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from zipfile import ZipFile

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import freeze
from scripts.graph_release import contrasts, locks
from scripts.graph_release.topology import Fact
from scripts.ordered_assessment.storage import export

from . import crossing, specification
from .public import PublicCase, public_code, read_case


def _graph(case: PublicCase, rules: tuple[specification.Obligation, ...]) -> dict:
    """Reconcile every projected fact with the original anonymous identifiers."""

    def translate(f):
        return Fact(*(case.names[c] for c in f[:2]), f[2])

    required = {
        frozenset(translate(f) for f in group) for group in case.graph["required"]
    }
    excluded = {translate(f) for f in case.graph["excluded"]}
    if required != {r.facts for r in rules if not r.forbid and r.facts} or excluded != {
        f for r in rules if r.forbid for f in r.facts
    }:
        raise ValueError("Formal obligations disagree with the frozen check")
    return {
        k: case.graph[k]
        for k in (
            "graph_scope",
            "paths",
            "probability",
            "scientific_conclusion",
            "necessary_conditions",
        )
    }


def examine(case: PublicCase) -> dict:
    """Numerical breakpoints only. A small difference can reflect solver error."""
    task = case.task
    rules = specification.compile_task(task)
    targets = task.names("targets")
    zero = dict.fromkeys(targets, 0.0)
    ordinary = contrasts.bounded(case.rows, zero)
    distinct = crossing.bounded(case.rows, zero)
    informative = [w for w in (*ordinary, *distinct) if w.clause]
    design = specification.implications(rules, informative)
    parts = {}
    for rule in rules:
        ids = design["components"][rule.key]["graph_witnesses"]
        parts[rule.key] = {
            "prohibits": rule.forbid,
            "graph_projection": sorted(rule.facts),
            "needs_additional_mechanism_evidence": rule.extra_semantics,
            "sensitivity_witnesses": ids,
            "largest_margin_by_target": {
                y: max(
                    informative[i].report()["minimum_worst_error"]
                    for i in ids
                    if informative[i].target == y
                )
                for y in sorted({informative[i].target for i in ids})
            },
        }
    return {
        "events": len(case.rows),
        "task": task.model_dump(mode="json"),
        "frozen": _graph(case, rules),
        "components": parts,
        "witnesses": [w.report() for w in informative],
        "same_design_differences": [w.report() for w in ordinary if not w.clause],
        "prohibition_conflict_candidates": design["conflicts"],
        "whole": {
            "scientific_decision": "unresolved",
            "probability": None,
            "reasons": ["no_declared_observation_law", "no_independent_rival_panel"],
        },
    }


def run(compiled: Path, method: Path, pin: str, root: Path) -> dict:
    version = freeze.load(method, pin)
    local = (
        "pathway_assessment/__init__",
        "pathway_assessment/public",
        "pathway_assessment/crossing",
        "pathway_assessment/specification",
        "pathway_assessment/audit",
        "graph_release/contrasts",
        "graph_release/causal_assess",
        "graph_release/topology",
    )
    with _lock(root), ZipFile(method / "MODELS.zip") as archive:
        seal = locks.pin(
            root, {"method": pin, "name": "public_coverage_v1"}, public_code(local)
        )
        records = {}
        for i, (k, item) in enumerate(sorted(version["tasks"].items())):
            case = read_case(compiled, k, item, archive)
            records[k] = locks.stage(
                root, f"task_{i:04d}", seal, partial(examine, case)
            )
        digest = export(root / "results.json", {"plan": seal, "tasks": records})
        return {"plan": seal, "digest": digest, "considered": len(records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("method", type=Path)
    parser.add_argument("pin")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))
