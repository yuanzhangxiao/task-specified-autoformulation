"""Freeze every complete fit and omission before opening scores in a separate CLI."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_complements
from scripts import run_automatic_construction as public

from . import locks, protected


def data(path: Path) -> tuple[str, list]:
    prompt, _ = orion_complements.files(path)
    return prompt.read_text(), public.events(path, "train")


def manifest(paths: list[Path]) -> dict:
    cases = {}
    for p in paths:
        prompt, rows = data(p)
        ids = [r["trajectory_id"] for r in rows]
        label = content_hash([prompt, ids])[:16]
        if p.name in cases:
            raise ValueError("Duplicate panel name")
        folds = {}
        for f, omit in orion_complements.complements(ids).items():
            train = [r for r in rows if r["trajectory_id"] not in omit]
            folds[f] = {"omit": omit, "public": content_hash([prompt, train])}
        cases[p.name] = {"label": label, "folds": folds}
    if not cases:
        raise ValueError("Empty panel")
    return cases


def code() -> dict:
    return {
        "training": protected.implementation(),
        "panel": locks.revision("panel"),
        "reader": content_hash(Path(public.__file__).read_text()),
        "splits": content_hash(Path(orion_complements.__file__).read_text()),
    }


def _run(root: Path, path: Path, fold: str, expected: dict) -> str:
    prompt, rows = data(path)
    train = [r for r in rows if r["trajectory_id"] not in expected["omit"]]
    if content_hash([prompt, train]) != expected["public"]:
        raise ValueError("Changed input event")
    export = protected.fit(root / path.name / fold, prompt, train)
    print(path.name, fold, export["route"], export["stage"], flush=True)
    return export["artifact_sha256"]


def verify(root: Path, cases: dict, pin: str) -> dict:
    """Require every fit, including a sealed reason for each non-forecast."""
    records = {}
    identity = protected.implementation()
    for name, case in cases.items():
        for f, expected in case["folds"].items():
            parent = root / name / f
            exp = sealed_read(parent / "export.json")
            meta = sealed_read(parent / "plan.json")
            fit = sealed_read(parent / "fit/choice.json")
            if (
                meta["code"] != identity
                or exp["plan"] != meta["artifact_sha256"]
                or meta["config"]["public"] != expected["public"]
                or exp["public"] != expected["public"]
                or exp["fit_receipt"] != fit["artifact_sha256"]
                or ((exp["model"] is None) != (exp["route"] == "abstain"))
                or (exp["route"] == "abstain" and not exp["reason"])
            ):
                raise ValueError("Unbound model or refusal")
            records[f"{name}/{f}"] = exp["artifact_sha256"]
    return {"plan": pin, "decisions": records}


def run(root: Path, paths: list[Path], workers: int = 1) -> dict:
    """Bound concurrency. Each fit may also use two subprocesses for confirmation."""
    if workers < 1:
        raise ValueError("Need at least one worker")
    with _lock(root):
        cases = manifest(paths)
        initial = code()
        pin = locks.pin(root, cases, initial)
        jobs = [
            (root, path, f, expected)
            for path in paths
            for f, expected in cases[path.name]["folds"].items()
        ]
        failures = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run, *job): job for job in jobs}
            for future in as_completed(futures):
                if error := future.exception():
                    _, path, f, _ = futures[future]
                    failures[path.name, f] = error
                    print(
                        path.name, f, type(error).__name__, str(error)[:260], flush=True
                    )
        if failures:
            raise RuntimeError(f"Unfinished {sorted(failures)}") from next(
                iter(failures.values())
            )
        if initial != code() or cases != manifest(paths):
            raise ValueError("Panel or implementation changed while fitting")
        return sealed_write(root / "locked.json", verify(root, cases, pin))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    print(run(args.root, args.paths, args.workers)["artifact_sha256"])
