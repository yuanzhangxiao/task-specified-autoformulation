"""Checkpointed, two-wave construction on public training trajectories only."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import loss

from . import invitations, menus, panels, priority, solver


def protocol(pin: str):
    extra = ids.PROJECT / "scripts/joint_fitting"
    return {
        "menus": pin,
        "arms": list(priority.ARMS),
        "pairs": priority.WIDTH,
        "rounds": priority.WAVES,
        "limit": loss.LIMIT,
        "objective": "whole",
        "runtime": _runtime(),
        "src": _source_identity(),
        "kernels": {p.name: ids.sha(p) for p in sorted(extra.glob("*.py"))},
        "code": {
            Path(p).name: ids.sha(Path(p))
            for p in (
                __file__,
                invitations.__file__,
                priority.__file__,
                solver.__file__,
            )
        },
    }


def inputs(base, root, plan, key, info, name, item, verify=False):
    p = panels.read(root / "enroll", key, info)
    t, ctx = panels.intake(base, p, verify)
    manifest = ids.read(root / "menus" / key / (name + ".json"), item["pin"])
    if (
        manifest["plan"] != item["plan"]
        or p["keys"][name] != manifest["value"]["basis"]
    ):
        raise ValueError("Wrong starting menu")
    data = ids.content_hash([plan, p["token"], p["reading"], p["files"]])
    return p, t, ctx, manifest["value"], data


def case(args):
    _, root, plan, key, info, name, item, verify = args
    p, t, ctx, menu, data = inputs(*args)
    parent = p["rows"][name]
    controls = invitations.continuation(t, p["fits"][name])
    folder = root / "fit" / key / name
    path = root / "fit" / "cache" / p["token"]
    decisions = {}
    for arm in priority.ARMS[::-1] if verify else priority.ARMS:
        history = {}
        for i in range(priority.WAVES):
            invite = invitations.plan_wave(t, ctx, arm, parent, menu, controls, history)
            tag = f"{arm}-{i}"
            rec = {
                "plan": plan,
                "packet": info["digest"],
                "start": name,
                "menu": item["pin"],
                "previous": decisions.get(f"{arm}-{i - 1}"),
                "slots": invite["slots"],
                "audit": invite["audit"],
            }
            schedule = ids.write(folder / (tag + "-plan.json"), rec)[ids.DIGEST]
            slots = {}
            for label, option in sorted(invite["slots"].items(), reverse=verify):
                slots[label] = solver.run(
                    t, ctx, data, path, option, parent, history, verify
                )
            if len(slots) != 2 * priority.WIDTH or history.keys() & slots.keys():
                raise ValueError("Different budget")
            history.update(slots)
            decisions[tag] = ids.write(
                folder / (tag + ".json"), {"schedule": schedule, "slots": slots}
            )[ids.DIGEST]
            print(
                key,
                name,
                tag,
                len(slots),
                sum(x["assessment"] is not None for x in slots.values()),
                flush=True,
            )
    return key, name, decisions


def study(base: Path, root: Path, pin: str, workers: int, verify: bool):
    dest = root / "fit"
    parents, by_task = menus.load(root, pin)
    plan = ids.write(dest / "protocol.json", protocol(pin))[ids.DIGEST]
    tasks = [
        (base, root, plan, k, parents[k], n, v, verify)
        for k, jobs in by_task.items()
        for n, v in jobs.items()
        if v["action"] == "construct"
    ]
    # Start the operational comparisons first, then run the auxiliary challenges.
    tasks.sort(
        key=lambda x: ("primary" not in x[6]["roles"], x[3], x[5]), reverse=verify
    )
    all_records = {k: {} for k in by_task}
    with ProcessPoolExecutor(workers) as pool:
        work = [pool.submit(case, job) for job in tasks]
        try:
            for future in as_completed(work):
                k, n, records = future.result()
                all_records[k][n] = records
        except BaseException:
            for future in work:
                future.cancel()
            raise
    if ids.content_hash(protocol(pin)) != plan:
        raise ValueError("Method changed during run")
    receipt = ids.write(dest / "index.json", {"plan": plan, "pools": all_records})[
        ids.DIGEST
    ]
    if verify:
        ids.write(dest / "reverse.json", {"receipt": receipt})
    print(receipt, flush=True)
    return receipt


def read(root: Path, pin: str, verified=True):
    dest = root / "fit"
    index = ids.read(dest / "index.json", pin)
    if verified:
        ids.read(dest / "reverse.json", ids.content_hash({"receipt": pin}))
    plan = ids.read(dest / "protocol.json", index["plan"])
    if ids.content_hash(protocol(plan["menus"])) != index["plan"]:
        raise ValueError("Inconsistent numerical method")
    parents, tasks = menus.load(root, plan["menus"])
    actual = {k: sorted(v) for k, v in index["pools"].items()}
    if actual != {
        k: sorted(n for n, i in jobs.items() if i["action"] == "construct")
        for k, jobs in tasks.items()
    }:
        raise ValueError("Unaccounted interventions")
    return index, parents, tasks


def records(root: Path, key: str, name: str, runs: dict, arm: str):
    if set(runs) != {f"{a}-{i}" for a in priority.ARMS for i in range(priority.WAVES)}:
        raise ValueError("Incomplete method comparison")
    result = {}
    tags = []
    for i in range(priority.WAVES):
        tag = f"{arm}-{i}"
        folder = root / "fit" / key / name
        wave = ids.read(folder / (tag + ".json"), runs[tag])
        doc = ids.read(folder / (tag + "-plan.json"), wave["schedule"])
        if (
            doc["start"] != name
            or doc["previous"] != runs.get(f"{arm}-{i - 1}")
            or len(wave["slots"]) != 2 * priority.WIDTH
            or result.keys() & wave["slots"].keys()
            or doc["slots"] != {k: v["option"] for k, v in wave["slots"].items()}
        ):
            raise ValueError("Unpaired wave")
        result.update(wave["slots"])
        tags.append(doc["audit"])
    return result, tags


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("menus")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Masked schedule and charge replay, no new fitting",
    )
    a = cli.parse_args()
    with _lock(a.root / "fit"):
        study(a.base, a.root, a.menus, a.workers, a.verify)
