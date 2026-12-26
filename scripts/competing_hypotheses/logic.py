"""Account for failed isolation with a transitive reachability relaxation.

Erase timing and physical semantics, keeping necessary paths only. Every
realization of the other clauses contains at least one choice of witness per
positive clause. Every path in its transitive closure is mandatory under
that choice. A counterexample here need not have a physical realization.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from itertools import product
from math import prod
from pathlib import Path

from scripts.graph_release.topology import Fact, Graph
from scripts.ordered_assessment.storage import export, read
from scripts.pathway_assessment.specification import Obligation

from .overlap import forced_by


def alternatives(rules: Sequence[Obligation], limit: int = 4096):
    """Enumerate minimal choices before closure. Refuse to infer from truncation."""
    axes = []
    bans = set()
    for r in rules:
        if r.forbid:
            bans.update(f for f in r.facts if f.kind == "path")
        elif r.facts and all(
            f.kind in ("path", "memory", "delayed_path") for f in r.facts
        ):
            axes.append(sorted({(f.source, f.target) for f in r.facts}))
    if prod(map(len, axes)) > limit:
        raise OverflowError("Path product exceeds proof budget")
    for row in product(*axes):
        g = Graph(edges=frozenset(row))
        closure = g.support(frozenset(y for _, y in row))
        if not bans.intersection(closure):
            yield g, closure


def account(r: Obligation, rules: Sequence[Obligation], limit: int = 4096) -> dict:
    """A proof uses other requirements only. No measured values enter here."""
    if r not in rules or len({k.key for k in rules}) != len(rules):
        raise ValueError("Missing or ambiguous requirement")
    if next(alternatives(rules, limit), None) is None:
        raise ValueError("Inconsistent path assumptions")
    premises = forced_by(r, rules)
    if premises:
        return {"reason": "local_implication", "premises": premises}
    if r.extra_semantics or r.forbid or any(f.kind != "path" for f in r.facts):
        return {"reason": "unresolved"}

    def example(others):
        return next(
            (g for g, paths in alternatives(others, limit) if not r.facts & paths), None
        )

    others = [k for k in rules if k != r]
    graph = example(others)
    if graph is not None:
        return {"reason": "relaxation_only", "example": sorted(graph.edges)}
    for k in others[:]:
        trial = [x for x in others if x != k]
        if example(trial) is None:
            others = trial
    return {"reason": "transitive_implication", "premises": [v.key for v in others]}


def analyze(structure: dict) -> dict:
    """Each explanation refers to a structural rather than statistical claim."""
    rules = [
        Obligation(
            name,
            frozenset(Fact(*f) for f in spec["facts"]),
            spec["forbid"],
            spec["semantic"],
        )
        for name, spec in structure["requirements"].items()
    ]
    results = {}
    for r in rules:
        rival = structure["arms"]["expanded"]["contrasts"][r.key]
        try:
            proof = account(r, rules)
        except OverflowError:
            proof = {"reason": "proof_budget"}
        if rival["status"] == "isolated":
            if "premises" in proof:
                raise AssertionError("Isolated competitor contradicts implication")
            proof = {"reason": "isolated"}
        results[r.key] = proof
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("sha")
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    data = read(a.source, a.sha)
    tasks = {k: analyze(r["structure"]) for k, r in data["tasks"].items()}
    count = Counter(proof["reason"] for t in tasks.values() for proof in t.values())
    digest = export(a.dest, {"source": a.sha, "tasks": tasks, "counts": count})
    print(json.dumps({"digest": digest, "counts": count}, indent=2))
