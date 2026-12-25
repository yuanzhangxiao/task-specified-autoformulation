"""Fit and seal policies from training rows and prior proposal receipts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.transfer_hybrid import records as r
from scripts.transfer_hybrid import train

from . import calibrate as c
from . import contest
from .market import BUDGET, WIDTH

PANEL_PIN = "d560e759b8052bfe3daf82651c146a1ccdc5dc2d0bf9bb36d32e88169b7de2a0"
EQUIPMENT_PIN = "51cdd5189f1f2fcb4877d4ebf9b27dd9cdf19f29b7ed64ee86cc60ac38a0dd52"
POLICY_PIN = "18bf6b590acbe2903e9a2e56afe53d24c2f19d5239338551562f58e62c4edfcb"


def enrollment(root: Path):
    entries = {}
    for name, pin in (("prospect", PANEL_PIN), ("equipment", EQUIPMENT_PIN)):
        rows = ids.read(root / f"{name}.json", pin)["batches"]
        entries.update({k: v["design"] for k, v in rows.items()})
    return entries


def context(design, history, policies=POLICY_PIN):
    return {
        "design": design,
        "reference": history,
        "policies": policies,
        "solver": c.version("consequences", "contest", "study"),
        "engine": train.environment(),
    }


def scopes(assignment, book, data, prior: bool):
    """Use all earlier tasks on new systems. Never train a policy on its old system."""
    result = {}
    old = set(assignment.values())
    for key, spec in book["cases"].items():
        label = c.group(r.training(data, key, spec).full.x)
        if prior:
            if assignment.get(key) != label:
                raise ValueError("Misaligned calibration case")
            result[key] = label
        else:
            if label in old or key in assignment:
                raise ValueError("Development inputs reused")
            result[key] = c.FULL
    return result


def check(row: dict, meta: dict) -> None:
    if row["context"] != meta:
        raise ValueError("Different allocation task")
    ids.exact(row["complete"], set(contest.names(contest.ALL)))
    ids.exact(row["prefix"], set(contest.names(contest.METHODS)))
    expected = set()
    for arm in ("complete", "prefix"):
        for name, record in row[arm].items():
            expected.add(record["model"])
            if arm == "complete" and record["slots"] != BUDGET:
                raise ValueError("Missing primary fit")
            if arm == "prefix" and record["trials"] != row["trial_cap"]:
                raise ValueError("Unequal parameter budget")
            if name in row["prefix"]:
                log = record["ledger"]
                if (
                    len(log["order"]) != record["slots"]
                    or len(log["charges"]) != record["slots"]
                    or sum(log["charges"]) != record["trials"]
                ):
                    raise ValueError("Unaccounted fit")
            if (
                name.endswith(("_guarded", "_s18"))
                and arm == "complete"
                and (
                    not record["has_core"]
                    or record["ledger"]["order"][: BUDGET - WIDTH]
                    != list(range(1, BUDGET - WIDTH + 1))
                )
            ):
                raise ValueError("Unprotected numerical core")
    ids.exact(row["models"], expected)
    for k, v in row["models"].items():
        if ids.content_hash(v) != k:
            raise ValueError("Model digest mismatch")


def fit_one(args):
    data, dest, key, spec, version, original, proposals, plans, scope, redo = args
    source = r.training(data, key, spec)
    info = {"key": key, "training": spec["training"], "study": version, "scope": scope}
    path = dest / "allocation" / f"{key}.json"
    if path.exists() and not redo:
        row = ids.read(path, read_json(path)[ids.DIGEST])
    else:
        previous = ids.read(data / "decisions" / f"{key}.json", original)["primary"]
        results = contest.compare(source, proposals, previous, plans)
        row = ids.write(path, {"context": info} | results)
    check(row, info)
    return key, row[ids.DIGEST]


def run(
    data: Path,
    dest: Path,
    design: str,
    history: str,
    calibration: Path,
    workers: int = 1,
    redo=False,
) -> str:
    if not 1 <= workers <= 12:
        raise ValueError("Worker count")
    prior = design == c.DEVELOPMENT
    if prior and history != c.HISTORY:
        raise ValueError("Different development experiment")
    if not prior and design not in enrollment(calibration.parent).values():
        raise ValueError("Unregistered panel")
    packet, ref = train.open_run(data, design, history)
    states, forms = train.verified_proposals(data, design, ref["states"], ref["forms"])
    assignment, plans = c.open_policies(calibration, POLICY_PIN)
    by_task = scopes(assignment, packet, data, prior)
    cfg = context(design, history)
    version = ids.content_hash(cfg)
    jobs = []
    for key, spec in sorted(packet["cases"].items()):
        leave = by_task[key]
        local = {v: plans[v][leave] for v in c.ARMS}
        jobs.append(
            (
                data,
                dest,
                key,
                spec,
                version,
                ref["results"][key],
                train.policies(key, states, forms),
                local,
                leave,
                redo,
            )
        )
    if workers == 1:
        cases = dict(map(fit_one, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            cases = dict(pool.map(fit_one, jobs))
    return ids.write(
        dest / "allocation.json", cfg | {"scopes": by_task, "cases": cases}
    )[ids.DIGEST]


def checked(data: Path, dest: Path, pin: str):
    primary = ids.read(dest / "allocation.json", pin)
    book = r.release(data, primary["design"])
    registered = context(primary["design"], primary["reference"])
    if primary != registered | {
        "scopes": primary["scopes"],
        "cases": primary["cases"],
        ids.DIGEST: pin,
    }:
        raise ValueError("Changed allocation code")
    version = ids.content_hash(registered)
    ids.exact(primary["cases"], set(book["cases"]))
    ids.exact(primary["scopes"], set(book["cases"]))
    prior = primary["design"] == c.DEVELOPMENT
    for key, spec in sorted(book["cases"].items()):
        row = ids.read(dest / "allocation" / f"{key}.json", primary["cases"][key])
        scope = primary["scopes"][key]
        if (scope != c.FULL) != prior:
            raise ValueError("Wrong training scope")
        check(
            row,
            {
                "key": key,
                "training": spec["training"],
                "study": version,
                "scope": scope,
            },
        )
    return primary, book


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "dest", "calibration"):
        cli.add_argument(name, type=Path)
    cli.add_argument("design")
    cli.add_argument("history")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--redo", action="store_true")
    a = cli.parse_args()
    print(run(a.data, a.dest, a.design, a.history, a.calibration, a.workers, a.redo))
