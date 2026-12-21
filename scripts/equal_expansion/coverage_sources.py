"""Which 20B terms used by a fitted model extended the deterministic catalogue?"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import (
    assess,
    breadth_check,
    catalogue,
    coverage_join,
    coverage_run,
    family_space,
    membership,
    menus,
)
from .membership import Term


def _poly(term: Term) -> membership.Polynomial:
    """Combine products of exponentials before checking for duplicates."""
    node = membership._tree(term.family)
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Mult)
        and all(
            isinstance(v, ast.Call) and v.func.id == "exp"
            for v in (node.left, node.right)
        )
    ):
        env = {
            var: {(str(j),): Fraction(term.scale)}
            for var, j in zip("XY", term.arguments, strict=False)
        }
        z = ast.BinOp(node.left.args[0], ast.Add(), node.right.args[0])
        poly = membership._formal(ast.Call(node.left.func, [z], []), env, True)
        return {k: v for k, v in poly.items() if k}
    return term.canonical


def identities(terms: tuple[Term, ...], queries: list[Term]) -> dict:
    """Represent a term with a proportional column or separately covered summands."""
    shapes = {}
    for i, term in enumerate(terms):
        poly = _poly(term)
        lead = poly[min(poly)]
        shapes[tuple(sorted((k, v / lead) for k, v in poly.items()))] = (i, lead)
    positive = {}
    for j, term in enumerate(queries):
        poly = _poly(term)
        lead = poly[min(poly)]
        key = tuple(sorted((k, v / lead) for k, v in poly.items()))
        if key in shapes:
            i, gain = shapes[key]
            parts = [(i, lead / gain)]
        elif len(poly) <= 3 and all(((k, 1),) in shapes for k in poly):
            parts = []
            for k, coeff in poly.items():
                i, gain = shapes[((k, 1),)]
                parts.append((i, coeff / gain))
        else:
            continue
        positive[j] = family_space.representation(terms, parts)
    return positive


def _verify(folder, seed, terms, targets, workers):
    """For the remaining terms certify absence of any three-column identity."""
    pin = content_hash([seed, family_space.key(terms), family_space.key(targets)])
    probes = membership.Probes(7, seed)
    projected = membership.project(
        probes.affine(), [probes.column(t) for t in [*terms, *targets]]
    )
    jobs = []
    for j, term in enumerate(projected[len(terms) :]):
        residuals = membership.project([term], projected[: len(terms)])
        jobs.append((folder / str(j), pin, j, [catalogue._point(r) for r in residuals]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checked = dict(pool.map(catalogue._stage, jobs))
    if len(checked) != len(targets):
        raise ValueError("Incomplete checks on additional terms")
    return [v["projected_sha256"] for v in checked.values()]


def run(root: Path, folder: Path, workers: int = 2) -> dict:
    """Read frozen choices only. Count use per draw, independently of its error."""
    cfg, _, data = coverage_run.load(folder / "main")
    repeat, _, _ = coverage_run.load(folder / "repeat")
    terms = coverage_join._decode(data["columns"])
    old, a = assess.load(root)
    new, b = breadth_check.load(root)
    index = sealed_read(folder / "comparison" / "plan.json")
    if index["experiments"][:2] != [old["artifact_sha256"], new["artifact_sha256"]]:
        raise ValueError("Inconsistent decisions")
    labels, choices = {}, []
    for budget, rows in zip(family_space.BUDGETS, (a, b), strict=True):
        for case, record in rows.items():
            for draw, scores in record["draws"].items():
                for method in menus.METHODS:
                    keys = []
                    for row in scores["scores"][method]["terms"]:
                        if row["source"] == "20b":
                            term = Term.read(row, cfg["slots"])
                            keys.append(labels.setdefault(term, len(labels)))
                    if keys:
                        choices.append(
                            {
                                "case": case,
                                "draw": draw,
                                "budget": budget,
                                "method": method,
                                "keys": keys,
                            }
                        )
    positive = identities(terms, list(labels))
    extra = [t for t in labels if labels[t] not in positive]
    path = folder / "sources"
    with _lock(path):
        receipts = [
            _verify(path / str(meta["seed"]), meta["seed"], terms, extra, workers)
            for meta in (cfg, repeat)
        ]
        return sealed_write(
            path / "summary.json",
            {
                "plan": index["artifact_sha256"],
                "script": content_hash(Path(__file__).read_text()),
                "terms": locks.plain(family_space.key(tuple(labels))),
                "identities": {str(k): v for k, v in positive.items()},
                "outside": [labels[t] for t in extra],
                "checks": receipts,
                "choices": choices,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    saved = run(args.root, args.output)
    print(len(saved["terms"]), "distinct,", len(saved["outside"]), "outside")
