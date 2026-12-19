"""Turn independent Gaussian evidence into graph hypotheses for review.

This optional analysis reads an existing release. It never tunes, updates or
supersedes the deployable model and never treats two analyses as replications.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.orion_training import public_rows

from . import (
    assessment,
    causal_assess,
    closure,
    language,
    locks,
    pipeline,
    projection,
    release,
)
from .flow_terms import Atom, base
from .search import Edit, Problem, search
from .topology import Clause, Fact, Graph


def implementation() -> dict:
    return {
        "analysis": locks.revision("projection", "closure", "specification"),
        "pipeline": pipeline.implementation(),
    }


def assessments(
    contract: dict, evidence: list, issued: dict, *, alpha: float, budget: int
) -> closure.Constraints:
    """Construct the full intersection lattice from the intervention design."""
    sd = contract["independent_gaussian_sd"]
    groups = causal_assess.EqualityEnvelope([inputs(r) for r in evidence], sd)
    law = projection.Mixture.bank(issued, sd)
    obs = causal_assess._values([r["targets"] for r in evidence], sd)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        return closure.test_graphs(groups, law, obs, alpha=alpha, budget=budget)


def universe(c: dict) -> tuple[Graph, tuple[Edit, ...]]:
    """A sketch menu of dynamical graphs. No coefficients are fitted here."""
    g = Graph()
    actions = []
    known = sorted(c["inputs"] + c["auxiliaries"] + c["covariates"])
    for y in c["targets"]:
        g |= base(y)
        for source in sorted(set(known + c["parents"][y])):
            for mode in ("identity", "lag"):
                if mode == "lag" and source in c["covariates"]:
                    continue
                edit = Atom("linear", (source,), mode).edit(y, len(actions))
                name = "direct" if mode == "identity" else "through a hidden state"
                actions.append(
                    Edit(
                        f"{source} to {y} {name}", edit.graph, edit.cost, edit.resources
                    )
                )
    return g, tuple(actions)


def _revision(
    c: dict,
    screen: closure.Constraints,
    required: tuple[Clause, ...],
    bans: Clause,
    *,
    nodes: int,
    keep: int,
) -> dict:
    """Search the same graph space under an explicit set of obligations."""
    base_graph, edits = universe(c)
    problem = Problem(base_graph, edits, required, bans, screen)
    wanted = frozenset(Fact(*x) for x in c["excluded"])
    result = search(problem, nodes=nodes, keep=keep)
    choices = []
    for s in result.solutions:
        graph = problem.graph(s.picked)
        support = graph.support(frozenset(c["targets"]))
        if not problem.eligible(graph):
            raise ArithmeticError("Graph search returned an infeasible witness")
        choices.append(
            {
                "cost": s.cost,
                "dependencies": [edits[i].name for i in s.picked],
                "requires_permission": sorted(
                    {(x.source, x.target) for x in support & wanted}
                ),
                "states": sorted(graph.states),
                "edges": sorted(graph.edges),
            }
        )
    return {
        "examples": choices,
        "status": result.status,
        "work": result.work,
        "next_lower_bound": result.frontier,
    }


def rejected(screen: closure.Constraints, absent: Clause) -> Clause | None:
    """Return a jointly necessary disjunction forbidden by the proposed ban."""
    return screen.obstruction(frozenset(screen.atoms) - causal_assess.closed(absent))


def reflect(
    c: dict, screen: closure.Constraints, *, keep: int = 3, nodes: int = 4096
) -> dict:
    """Distinguish the scientific evidence, original constraints and review sketches."""
    if not screen.allowed:
        return {
            "action": "review_observations_or_assumptions",
            "original": None,
            "review_only": None,
        }
    required = tuple(frozenset(Fact(*t) for t in clause) for clause in c["required"])
    bans = frozenset(Fact(*x) for x in c["excluded"])
    contested = rejected(screen, bans)
    original = _revision(c, screen, required, bans, nodes=nodes, keep=keep)
    review = None
    if contested:
        action = "review_prohibition"
        review = _revision(c, screen, required, frozenset(), nodes=nodes, keep=keep)
    elif not original["examples"]:
        action = (
            "unresolved_search"
            if original["status"] == "incomplete"
            else "review_graph_menu_and_requirements"
        )
    else:
        action = "retain_compatible_graphs"
    # This query is counterfactual. A positive requirement can be supported
    # even when the best evidence does not identify an individual source.
    evidence = []
    for clause in required:
        cut = rejected(screen, clause)
        evidence.append(
            {
                "requested": sorted(clause),
                "jointly_supported": bool(cut),
                "evidence": sorted(cut) if cut else [],
            }
        )
    return {
        "action": action,
        "necessary_but_forbidden": sorted(contested) if contested else [],
        "required": evidence,
        "original": original,
        "review_only": review,
    }


def _inputs(root: Path, prompt: str, rows: list[dict]):
    """Re-bind the disjoint evidence split, pre-issued predictions and export."""
    outer = sealed_read(root / "export.json")
    source = content_hash([prompt, rows])
    if (
        outer["semantics"] != content_hash(pipeline.implementation())
        or outer["public"] != source
        or outer.get("protocol") != pipeline.VERSION
        or outer.get("training_only") is not True
    ):
        raise ValueError("Changed release code or training data")
    if outer["inference"]["status"] != "conditional_point_mixture":
        raise ValueError("Require an issued assessment under a declared Gaussian law")
    c = language.interpret(prompt, rows)
    a, b = assessment.split(rows)
    area = root / "assessment"
    report = sealed_read(area / "summary.json")
    code = causal_assess.implementation()
    plan = sealed_read(area / "plan.json")
    bank = sealed_read(area / "bank.json")
    issued = sealed_read(area / "issued.json")
    if (
        report != outer["inference"]
        or report["plan"] != plan["artifact_sha256"]
        or plan["code"] != code
        or plan["config"]
        != {"specification": content_hash(c), "data": content_hash(rows)}
        or bank["plan"] != content_hash([c, a, code])
        or bank["value"]["fit_ids"] != [r["trajectory_id"] for r in a]
        or report["assessment_ids"] != [r["trajectory_id"] for r in b]
        or issued["plan"] != content_hash([bank["value"], [inputs(r) for r in b]])
        or report["forecast_receipt"] != content_hash(issued["value"])
    ):
        raise ValueError("Different training or assessment design")
    return outer, c, b, issued["value"]


def run(
    root: Path,
    fit: Path,
    packet: Path,
    *,
    alpha: float = 0.025,
    budget: int = 2048,
    keep: int = 3,
    nodes: int = 4096,
) -> dict:
    """A separate choice of statistical procedure on B, never a second update."""
    text, data = release.packet(packet)
    original, c, b, issued = _inputs(fit, text, public_rows(text, data))
    config = {
        "fit": original["artifact_sha256"],
        "alpha": alpha,
        "budget": budget,
        "keep": keep,
        "nodes": nodes,
    }
    with _lock(root):
        pin = locks.pin(root, config, implementation())
        result = assessments(c, b, issued, alpha=alpha, budget=budget)
        revision = reflect(c, result, keep=keep, nodes=nodes)
        return sealed_write(
            root / "summary.json",
            locks.plain(
                {
                    "training_only": True,
                    "plan": pin,
                    "prospective_forecast_changed": False,
                    "scope": "One fixed assessment. Do not reuse the same outcomes.",
                    "policy": config,
                    "closure": asdict(result),
                    "statements": original["inference"]["statements"],
                    "review": revision,
                }
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.025)
    parser.add_argument("--budget", type=int, default=2048)
    args = parser.parse_args()
    report = run(args.root, args.fit, args.public, alpha=args.alpha, budget=args.budget)
    print(json.dumps(report["review"], indent=2))
