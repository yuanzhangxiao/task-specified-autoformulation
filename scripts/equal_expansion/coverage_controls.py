"""Evaluate all admissible bindings before truncation and retain archived controls."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import (
    assess,
    breadth_check,
    coverage_join,
    coverage_run,
    family_space,
    membership,
    menus,
    panel,
)
from .membership import Term


def _normalize(term: Term) -> Term:
    """Recognize an equivalent spelling of sigmoid before a span calculation."""
    node = membership._tree(term.family)
    match node:
        case ast.BinOp(
            ast.Constant(1),
            ast.Div(),
            ast.BinOp(
                ast.Constant(1),
                ast.Add(),
                ast.Call(ast.Name("exp"), [ast.UnaryOp(ast.USub(), argument)], []),
            ),
        ):
            return Term(f"sigmoid({ast.unparse(argument)})", term.scale, term.arguments)
    return term


def expanded(slots: dict, forms: list[str]) -> tuple[Term, ...]:
    """Preserve every legal scale and argument assignment, including repeats."""
    return tuple(
        _normalize(Term.read(row | {"expression": text}, slots))
        for text, row in menus.search.menu(slots, tuple(forms)).items()
    )


def _audit(basis: tuple, items: list, seed: int) -> dict:
    """Test each response in isolation, allowing its columns to mix freely."""
    blocks = [item["block"] for item in items]
    answers = membership.certify(
        membership.Probes(3 + len(basis) + max(map(len, blocks)) + 5, seed),
        basis,
        blocks,
        panel.draw(),
        [[item["id"] - 1] for item in items],
    )
    return {
        "records": [
            {
                "id": item["id"],
                "draw": item["draw"],
                "terms": family_space.key(item["block"]),
                "represented": bool(answer[0]),
            }
            for item, answer in zip(items, answers, strict=True)
        ]
    }


def _means(record: dict) -> dict:
    """Keep each equation as the unit of comparison for subsidiary analyses."""
    trials = list(record["draws"].values())
    return {
        k: fmean(row["scores"][k]["fresh"] for row in trials)
        for k in trials[0]["scores"]
        if not k.endswith("_unchosen")
    }


def run(root: Path, folder: Path) -> dict:
    """Attach additional evaluator-only checks to the frozen comparisons."""
    joined = coverage_join.load(folder)
    plan = sealed_read(folder / "comparison/plan.json")
    first, second = [coverage_run.load(folder / k) for k in ("main", "repeat")]
    a, primary = assess.load(root)
    b, wider = breadth_check.load(root)
    if [a["artifact_sha256"], b["artifact_sha256"]] != plan["experiments"][:2] or [
        r[0]["artifact_sha256"] for r in (first, second)
    ] != plan["audits"]:
        raise ValueError("Different study or audit")
    cases, items = {}, []
    for law in joined["laws"]:
        case = law["case"]
        cases[case] = {"primary": _means(primary[case]), "wider": _means(wider[case])}
        if law["catalogue"] or not law["literal"]:
            continue
        for draw, result in primary[case]["draws"].items():
            items.append(
                {
                    "id": law["id"],
                    "draw": draw,
                    "block": expanded(first[0]["slots"], result["response"]["forms"]),
                }
            )
    path = folder / "controls"
    with _lock(path):
        pin = sealed_write(
            path / "plan.json",
            {
                "joined": joined["artifact_sha256"],
                "script": content_hash(Path(__file__).read_text()),
                "inputs": content_hash(
                    [family_space.key(item["block"]) for item in items]
                ),
            },
        )
        receipts = []
        for config, checks, _ in (first, second):
            seed = config["seed"]
            common = coverage_join._decode(checks["common"])
            receipts.append(
                locks.stage(
                    path,
                    f"check-{seed}",
                    pin["artifact_sha256"],
                    lambda common=common, seed=seed: _audit(common, items, seed),
                )
            )
        if receipts[0] != receipts[1]:
            raise ValueError("Inconsistent classification of complete responses")
        return sealed_write(
            path / "summary.json",
            {
                "plan": pin["artifact_sha256"],
                "cases": cases,
                "untruncated": receipts[0]["records"],
            },
        )


def load(folder: Path, joined: dict) -> dict:
    """Read the controls only when their origin matches the paired experiment."""
    plan = sealed_read(folder / "controls/plan.json")
    data = sealed_read(folder / "controls/summary.json")
    if (
        plan["script"] != content_hash(Path(__file__).read_text())
        or plan["joined"] != joined["artifact_sha256"]
        or data["plan"] != plan["artifact_sha256"]
    ):
        raise ValueError("Unverified controls")
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    rows = run(args.root, args.folder)["untruncated"]
    print(sum(row["represented"] for row in rows), "of", len(rows), "responses")
