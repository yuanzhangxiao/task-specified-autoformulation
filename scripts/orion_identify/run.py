"""Fit the full set and then two complement panels, preserving each slot."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_extrapolation import train
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold

from . import solve


def identity():
    """Include the numerical environment and all directly reused fit code."""
    return {
        "upstream": cold.identity(),
        "files": {
            str(p.name): content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(solve.__file__),
                Path(solve.change.__file__),
                Path(__file__).with_name("__init__.py"),
            )
        },
        "grouping": train.identity()["files"],
    }


def roster(a):
    """Honor the earlier assignments, checking role and training hashes per fit."""
    case = a.public.name
    cold.separate(a.root, [a.public, a.v4, a.grouped, a.segments])
    parts = parents.manifest([a.public])[case]
    reg = sealed_read(a.grouped / "plan.json")["config"]
    group = reg["tasks"][case]
    drivers = [
        {k: r[k] for k in ("time", "inputs", "trajectory_id")}
        for r in release.packet(a.public)[1]
    ]
    design = train.groups.group(drivers, reg["count"])
    if locks.plain(design) != group["design"] or design["folds"] != [
        v["omit"] for v in group["parts"].values()
    ]:
        raise ValueError("Changed command split")
    jobs = {}
    for mode, specs in (("event", parts), ("group", group["parts"])):
        method = parents.complement if mode == "event" else train.complement
        for key, spec in specs.items():
            text, rows = method(a.public, spec)
            scope, _ = cold.scope(text, rows)
            if "mode" not in scope:
                raise ValueError("No eligible signed feedback contract")
            if mode == "event":
                path = a.v4 / case / key / "fits"
            elif scope["mode"] == "segment":
                path = a.segments / case / key / "cycle"
            else:
                path = a.grouped / case / key / "selection/cycle"
            receipt = cold.read(path, rows, "v4")
            parent = receipt["model"]
            solve.context(rows, parent)
            tag = f"{mode}/{key}" if spec["omit"] else "full"
            if tag in jobs or Path(key).name != key or key in (".", ".."):
                raise ValueError("Nonunique or unsafe assignment")
            record = {
                "parent": parent["artifact_sha256"],
                "receipt": receipt["receipt"],
                "prior_calls": receipt["evaluations"],
                "eligible": scope["mode"],
                "training": content_hash([text, rows]),
                "omit": spec["omit"],
            }
            jobs[tag] = (record, rows, parent)
    if "full" not in jobs:
        raise ValueError("Need a full fitting control")
    return jobs


def config(jobs):
    return {
        "graph": solve.m.VERSION,
        "slots": list(solve.STARTS),
        "screen": solve.SCREEN,
        "cap": solve.CAP,
        "near": solve.NEAR,
        "jobs": {k: v[0] for k, v in jobs.items()},
    }


def worker(root, tag, slot, stamp, rows, parent, informed=None):
    """Checkpoint one bounded slot. No other rows visible to an ordinary fit."""
    tick = perf_counter()
    destination = root / tag
    key = content_hash([stamp, tag, slot])
    trial = locks.stage(
        destination, slot, key, lambda: solve.trial(rows, parent, slot, informed)
    )
    opt = trial.get("optimizer", {})
    model = trial.get("model", {})
    print(
        tag,
        slot,
        opt.get("evaluations"),
        model.get("training_nmse", trial.get("failure")),
        model.get("converged"),
        round(perf_counter() - tick, 2),
        flush=True,
    )
    return (tag, slot), trial


def recover(root, tag, stamp, slots):
    """Check all slot bindings, including unread or unsuccessful alternatives."""
    trials = {}
    for slot in slots:
        item = sealed_read(root / tag / (slot + ".json"))
        if (
            item["plan"] != content_hash([stamp, tag, slot])
            or item["value"]["slot"] != slot
        ):
            raise ValueError("Changed fit binding")
        trials[slot] = item["value"]
    return trials


def results(root, tag, stamp, parent):
    trials = recover(root, tag, stamp, solve.STARTS)
    decision, pool = solve.decisions(parent, trials)
    record = decision | {
        "plan": stamp,
        "assignment": tag,
        "trials": content_hash(trials),
        "accepted": {k: m["artifact_sha256"] for k, m in pool.items()},
    }
    return record, pool, trials


def verified(a):
    """Rebuild every clean choice without invoking the solver or creating files."""
    jobs = roster(a)
    stamp = cold.check_plan(a.root, config(jobs), identity())
    receipt = sealed_read(a.root / "decisions.json")
    ledger = {}
    keys = {}
    for tag, (_, _, parent) in jobs.items():
        result = results(a.root / "clean", tag, stamp, parent)
        saved = sealed_read(a.root / "clean" / tag / "decision.json")
        keys[tag] = saved.pop("artifact_sha256")
        if result[0] != saved:
            raise ValueError("Checkpoint differs from the decision")
        ledger[tag] = result
    if receipt["plan"] != stamp or receipt["records"] != keys:
        raise ValueError("Inconsistent decision ledger")
    return receipt["artifact_sha256"], jobs, ledger


def fit(a):
    jobs = roster(a)
    with _lock(a.root):
        code = identity()
        stamp = locks.pin(a.root, config(jobs), code)
        print("fit plan", stamp, flush=True)
        base = a.root / "clean"
        receipts = {}
        for group in (["full"], [k for k in jobs if k != "full"]):
            for tag in group:
                (base / tag).mkdir(parents=True, exist_ok=True)
            work = [
                (base, tag, slot, stamp, jobs[tag][1], jobs[tag][2])
                for tag in group
                for slot in solve.STARTS
            ]
            train.execute(worker, work, a.workers)
            for tag in group:
                record, _, _ = results(base, tag, stamp, jobs[tag][2])
                saved = sealed_write(base / tag / "decision.json", record)
                receipts[tag] = saved["artifact_sha256"]
                print(tag, record["choices"], flush=True)
        if code != identity():
            raise ValueError("Fitting implementation changed")
        return sealed_write(
            a.root / "decisions.json", {"plan": stamp, "records": receipts}
        )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "issue", "diagnose", "score", "verify"))
    for k in ("public", "v4", "grouped", "segments", "root"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    return p


def main():
    args = parser().parse_args()
    if args.stage == "fit":
        result = fit(args)
    else:
        from . import panel

        result = panel.run(args)
    print(args.stage, result["artifact_sha256"], flush=True)


if __name__ == "__main__":
    main()
