"""Matched omission audit on public development trajectories only.

Keep every first pass and ablate residual revisions by applying exactly the
same release rule to the prefix before those edits. Neither original
challenge schedules nor independent assessments enter this diagnostic.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import forecast_decision, orion_complements

from . import (
    basis,
    construct,
    flow,
    flow_solve,
    language,
    locks,
    pipeline,
    release,
    replay,
)
from .search import Problem
from .topology import Graph

ARMS = ("first", "continuous_without_edits", "final")


def manifest(paths: list[Path]) -> dict:
    """Set the folds by identifier before deciding which equations to keep."""
    cases = {}
    for p in paths:
        text, train = release.packet(p)
        if not p.name.isidentifier() or p.name in cases or not language.portable(text):
            raise ValueError("Require unique named portable development packets")
        ids = [r["trajectory_id"] for r in train]
        cases[p.name] = {}
        for fold, ids_out in orion_complements.complements(ids).items():
            subset = [r for r in train if r["trajectory_id"] not in ids_out]
            cases[p.name][fold] = {
                "omit": ids_out,
                "public": content_hash([text, subset]),
            }
    if not cases:
        raise ValueError("No development packets")
    return cases


def _prefix(root: Path, text: str, train: list[dict], export: dict) -> dict:
    """Reconstruct the decision before any residual-based edits."""
    choice = export["choice"]
    if not export["expanded"] or (choice["model"] is None and "receipts" not in choice):
        return choice
    trials = []
    after = False
    for i, receipt in enumerate(choice["receipts"]):
        t = sealed_read(root / "revision" / f"fit-{i:02}.json")["value"]
        if content_hash(t) != receipt:
            raise ValueError("Invalid training trial")
        if "edit" in t["model"]:
            after = True
        elif after:
            raise ValueError("Non-prefix ablation")
        else:
            trials.append(t)
    if not after:
        return choice
    c = language.interpret(text, train)
    info = flow.geometry(c, train, basis.settings(train, c))
    cuts = construct.compile_evidence(c, train)
    checker = Problem(Graph(), (), cuts.required, cuts.forbidden, cuts.statistical)
    _, records = flow_solve.prepare(c, info, train)
    screens = [
        sealed_read(root / "revision" / f"local-{rule}.json")["value"]
        for rule in flow.POLICY["conventions"]
    ]
    result = flow._choose(trials, checker, c, records, screens)
    return sealed_write(
        root / "before-edits.json",
        locks.plain(
            {
                "engine": "continuous",
                "public": choice["public"],
                "full_receipt": choice["artifact_sha256"],
                "semantics": choice["semantics"],
                **result,
            }
        ),
    )


def fit(item: tuple) -> tuple[str, dict]:
    root, folder, fold, spec = item
    text, rows = release.packet(folder)
    train = [r for r in rows if r["trajectory_id"] not in spec["omit"]]
    if content_hash([text, train]) != spec["public"]:
        raise ValueError("Changed training fold")
    folder_out = root / folder.name / fold
    final = pipeline.fit(folder_out, text, train)
    first = sealed_read(folder_out / "first" / "export.json")["choice"]
    before = _prefix(folder_out, text, train, final)
    key = f"{folder.name}/{fold}"
    print(key, first["route"], before["route"], final["route"], flush=True)
    return key, dict(
        zip(
            ARMS,
            [q["artifact_sha256"] for q in (first, before, final["choice"])],
            strict=True,
        )
    )


def _models(root, locked):
    export = sealed_read(root / "export.json")
    choice = export["choice"]
    prefix = root / "before-edits.json"
    arms = dict(
        zip(
            ARMS,
            [
                sealed_read(root / "first" / "export.json")["choice"],
                sealed_read(prefix) if prefix.exists() else choice,
                choice,
            ],
            strict=True,
        )
    )
    if (
        any(q["public"] != export["public"] for q in arms.values())
        or {k: q["artifact_sha256"] for k, q in arms.items()} != locked
        or any(not release._verified(q) for q in arms.values())
    ):
        raise ValueError("Decision changed before scoring")
    return arms


def _score(root: Path, path: Path, cases: dict, saved: dict) -> dict:
    text, rows = release.packet(path)
    results = {k: [] for k in ARMS}
    details = {}
    for fold, spec in cases.items():
        train = [r for r in rows if r["trajectory_id"] not in spec["omit"]]
        other = [r for r in rows if r["trajectory_id"] in spec["omit"]]
        scales = replay.deviations(train)
        arms = _models(root / path.name / fold, saved[f"{path.name}/{fold}"])
        details[fold] = {}
        for k, choice in arms.items():
            if content_hash([text, train]) != choice["public"]:
                raise ValueError("Wrong training rows at scoring")
            m = choice.get("model") or {}
            details[fold][k] = {
                "route": choice["route"],
                "engine": choice["engine"],
                "edit": m.get("edit"),
                "cost": m.get("cost"),
                "work": choice.get("work", {}),
            }
            call = partial(
                flow.predict if choice["engine"] == "continuous" else release.forecast,
                choice,
            )
            for r in other:
                event = replay.score(r, choice["route"], scales, call)
                results[k].append(event | {"fold": fold})
    stats = {}
    for k, ledger in results.items():
        if sorted(r["event"] for r in ledger) != sorted(
            r["trajectory_id"] for r in rows
        ):
            raise ValueError("Omission partition changed")
        stats[k] = forecast_decision.summarize(
            ledger, details["full"][k]["route"] != "abstain"
        )
    return {"details": details, "events": results, "stats": stats}


def _code():
    return {
        "entry": locks.revision("development", "replay"),
        "pipeline": pipeline.implementation(),
        "helpers": [
            content_hash(Path(x.__file__).read_text())
            for x in (
                orion_complements,
                forecast_decision,
                forecast_decision.joint_forecast_score,
            )
        ],
    }


def run(root: Path, paths: list[Path], workers: int = 1) -> dict:
    if workers < 1:
        raise ValueError("At least one worker")
    with _lock(root):
        cases = manifest(paths)
        code = _code()
        pin = locks.pin(root, cases, code)
        jobs = [(root, p, f, s) for p in paths for f, s in cases[p.name].items()]
        if workers == 1:
            records = dict(map(fit, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                records = dict(pool.map(fit, jobs))
        if cases != manifest(paths) or code != _code():
            raise ValueError("Development panel changed")
        locked = sealed_write(root / "locked.json", {"plan": pin, "records": records})
        outcomes = {p.name: _score(root, p, cases[p.name], records) for p in paths}
        if cases != manifest(paths) or code != _code():
            raise ValueError("Scoring sources changed")
        return sealed_write(
            root / "summary.json",
            {"locked": locked["artifact_sha256"], "cases": outcomes},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    print(run(args.root, args.paths, args.workers)["artifact_sha256"])
