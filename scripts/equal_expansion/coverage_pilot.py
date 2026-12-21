"""Separate audit of the earlier two compact panels with unequal fitting counts."""

from __future__ import annotations

import argparse
from math import comb
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import search, subsets
from scripts.graph_release import locks
from scripts.interaction_evidence import compact, geometry, supplement

from . import coverage_controls, coverage_sources, membership
from .membership import Term


def verify(items: list[dict], seed: int) -> list[dict]:
    """Check the earlier actual rosters, which allowed any three columns together."""
    probes = membership.Probes(80, seed)
    columns = {
        t: probes.column(t)
        for t in dict.fromkeys(t for row in items for t in row["terms"])
    }
    affine = probes.affine()
    results = []
    for row in items:
        term = Term(row["shape"], 3, (0, 1))
        terms = tuple(t for t in row["terms"] if t.canonical)
        witness = coverage_sources.identities(terms, [term]).get(0, [])
        basis = membership.independent((), terms)
        (residual,) = membership.project(
            [*affine, *(columns[t] for t in basis)], [probes.column(term)]
        )
        if bool(witness) == any(0 not in z for z in residual):
            raise ArithmeticError("Could not settle pilot coverage")
        results.append({"offered": bool(witness), "identity": witness})
    return results


def _panel(root: Path, name: str) -> tuple[str, list]:
    """Use only the checked inputs, selected fits and scores from the pilot."""
    data = supplement.read(root, name, {})
    choices = supplement.train_choices(root / "compact" / name)
    generator = compact.examples(name)
    records = []
    for i, (case, row) in enumerate(sorted(data["cases"].items())):
        if case != f"case-{i:02d}":
            raise ValueError("Unexpected pilot index")
        training = generator.training(i)
        forms = row["answers"]["fixed"]["forms"]
        if (
            content_hash(training) != row["hash"]
            or geometry.fixed(row["clue"]) != forms
        ):
            raise ValueError("Changed pilot inputs")
        terms = coverage_controls.expanded(
            training["slots"], list(search.families("wide", 0)) + forms
        )
        arm = row["arms"]["fixed_combined"]
        if arm["supports"] != sum(
            comb(len(terms), j) for j in range(subsets.LIMIT + 1)
        ):
            raise ValueError("Incomplete pilot roster")
        trial = choices[case]
        methods = {
            k: row["arms"][k + "_combined"]["exhaustive"] for k in ("fixed", "guided")
        }
        if any(trial["train"][k] != methods[k]["training"] for k in methods):
            raise ValueError("Training seal does not match")
        records.append(
            {
                "panel": name,
                "case": case,
                "shape": row["truth"],
                "terms": terms,
                "fixed": methods["fixed"]["fresh"],
                "guided": methods["guided"]["fresh"],
                "selected": methods[trial["method"]]["fresh"],
            }
        )
    return data["artifact_sha256"], records


def run(root: Path, folder: Path) -> dict:
    """Keep pilot means and allocation rules separate from the main comparison."""
    tags, panels = zip(
        *(_panel(root, name) for name in ("crossed", "random")), strict=True
    )
    items = [item for group in panels for item in group]
    path = folder / "pilot"
    with _lock(path):
        pin = sealed_write(
            path / "plan.json",
            {
                "panels": list(tags),
                "code": [
                    content_hash(Path(p).read_text())
                    for p in (
                        __file__,
                        membership.__file__,
                        coverage_sources.__file__,
                        coverage_controls.__file__,
                        supplement.__file__,
                    )
                ],
            },
        )["artifact_sha256"]
        audits = [
            locks.stage(
                path,
                f"audit-{seed}",
                pin,
                lambda seed=seed: {"records": verify(items, seed)},
            )["records"]
            for seed in (membership.SEED, 881205)
        ]
        if audits[0] != audits[1]:
            raise ValueError("Pilot classification disagrees")
        records = []
        for item, result in zip(items, audits[0], strict=True):
            item.pop("terms")
            records.append(item | result)
        groups = {}
        for title in ("crossed", "random", "all"):
            for offered in (True, False):
                rows = [
                    r
                    for r in records
                    if r["offered"] == offered
                    and (title == "all" or r["panel"] == title)
                ]
                groups[f"{title}-{int(offered)}"] = {
                    "n": len(rows),
                    **{
                        method: fmean(r[method] for r in rows)
                        for method in ("fixed", "guided", "selected")
                        if rows
                    },
                }
        return sealed_write(
            path / "summary.json", {"plan": pin, "rows": records, "groups": groups}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    print(run(args.root, args.folder)["groups"])
