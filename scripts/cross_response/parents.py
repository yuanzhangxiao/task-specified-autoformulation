"""Regenerate the frozen parents independently on each public training subset.

No prior model or score is an input to regeneration. An optional equality check
is a separate pass over the resulting export identities only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_complements
from scripts.graph_release import frozen, locks, release


def manifest(paths: list[Path]) -> dict:
    """Assign identifier-only holdouts before loading any model."""
    cases = {}
    for path in sorted(paths):
        if path.name in cases:
            raise ValueError("Repeated packet folder name")
        text, rows = release.packet(path)
        ids = [r["trajectory_id"] for r in rows]
        folds = {}
        for key, omit in orion_complements.complements(ids).items():
            subset = [r for r in rows if r["trajectory_id"] not in omit]
            folds[key] = {"omit": omit, "public": content_hash([text, subset])}
        if sorted(i for f in folds.values() for i in f["omit"]) != sorted(ids):
            raise ValueError("Omissions must partition the public training events")
        cases[path.name] = folds
    if not cases:
        raise ValueError("No public packet")
    return cases


def complement(path: Path, fold: dict) -> tuple[str, list[dict]]:
    text, rows = release.packet(path)
    subset = [r for r in rows if r["trajectory_id"] not in fold["omit"]]
    if content_hash([text, subset]) != fold["public"]:
        raise ValueError("Different training complement")
    return text, subset


def check(ex: dict, public: str, semantics: str) -> None:
    """Require a bound decision under exactly the frozen implementation."""
    if (
        not release._verified(ex)
        or ex["protocol"] != frozen.VERSION
        or ex["training_only"] is not True
        or ex["public"] != public
        or ex["semantics"] != semantics
        or ex["route"] not in {"abstain", "original", "warning"}
    ):
        raise ValueError("Incompatible frozen receipt")
    if ex["route"] == "abstain":
        return
    payload = ex["payload"]
    review = ex["review"]
    if (
        not release._verified(payload)
        or payload["public"] != public
        or review["verdict"] != "pass"
        or review["export"] != payload["artifact_sha256"]
        or not review["alternatives"]
        or review["alternatives"][0]["verdict"] != "pass"
        or review["alternatives"][0]["alternative"] != 0
        or (
            ex["engine"] != "bounded"
            and (
                payload["artifact_sha256"] != ex["base"]["digest"]
                or ex["engine"] != payload["engine"]
            )
        )
    ):
        raise ValueError("Incompatible reviewed model")


def read(root: Path, name: str, key: str, fold: dict, semantics: str) -> dict:
    ex = sealed_read(root / name / key / "export.json")
    check(ex, fold["public"], semantics)
    return ex


def _fit(job):
    path, folder, key, fold, semantics = job
    ex = frozen.fit(folder, *complement(path, fold))
    check(ex, fold["public"], semantics)
    return path.name, key, ex["artifact_sha256"]


def regenerate(root: Path, paths: list[Path], workers: int = 1) -> dict:
    if workers < 1:
        raise ValueError("At least one worker is needed")
    specs = manifest(paths)
    method = frozen.implementation()
    semantics = content_hash(method)
    with _lock(root):
        pin = locks.pin(
            root,
            {"cases": specs, "rule": "gaussian"},
            {"parent": method, "driver": content_hash(Path(__file__).read_text())},
        )
        jobs = [
            (p, root / p.name / key, key, f, semantics)
            for p in sorted(paths)
            for key, f in specs[p.name].items()
        ]
        exports = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = [pool.submit(_fit, job) for job in jobs]
            for i, x in enumerate(as_completed(pending), 1):
                name, key, digest = x.result()
                exports.setdefault(name, {})[key] = digest
                print(f"{i}/{len(jobs)} {name} {key} {digest[:10]}", flush=True)
        return sealed_write(root / "parents.json", {"plan": pin, "exports": exports})


def compare(fresh: dict, archive: Path) -> list[tuple[str, str]]:
    return [
        (name, k)
        for name, folds in sorted(fresh["exports"].items())
        for k, d in sorted(folds.items())
        if sealed_read(archive / name / k / "export.json")["artifact_sha256"] != d
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--compare", type=Path)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    result = regenerate(args.root, args.paths, args.workers)
    if args.compare:
        differences = compare(result, args.compare)
        print(f"Changed exports {differences}")
        if differences:
            raise SystemExit(1)
