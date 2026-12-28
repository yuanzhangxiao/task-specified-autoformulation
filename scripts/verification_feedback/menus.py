"""Precommit the identical equation menu available to both reconstruction arms."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import decisions, edits, library, panels, screen


def protocol(receipt: str) -> dict:
    return {
        "enrolled": receipt,
        "correction": ids.sha(
            ids.PROJECT / "docs/PHASE_C_VERIFICATION_FEEDBACK_CORRECTION.md"
        ),
        "source": {
            Path(p).name: ids.sha(Path(p))
            for p in (__file__, library.__file__, edits.__file__, screen.__file__)
        },
    }


def request(packet: dict, name: str) -> str:
    if not decisions.requests(packet["rows"][name]["checks"]):
        return "no_edit"
    if name not in packet["keys"]:
        return "unavailable_equations"
    return "construct"


def generate(args):
    base, root, plan, key, info, verify = args
    p = panels.read(root / "enroll", key, info)
    t, ctx = panels.intake(base, p, verify)
    records = {}
    tasks = None
    for name, parts in sorted(p["jobs"].items(), reverse=verify):
        action = request(p, name)
        out = {"roles": parts, "action": action}
        if action == "construct":
            if tasks is None:
                tasks = library.Task.make(t, ctx.program)
            stamp = ids.content_hash([plan, info["digest"], name])
            folder = root / "menus" / key
            calc = partial(library.options, tasks, p["fits"][name])
            if verify:
                menu = calc()
                ids.read(
                    folder / (name + ".json"),
                    ids.content_hash({"plan": stamp, "value": menu}),
                )
            else:
                menu = locks.stage(folder, name, stamp, calc)
            if menu["basis"] != p["keys"][name]:
                raise ValueError("Wrong parent")
            out.update(
                pin=ids.content_hash({"plan": stamp, "value": menu}),
                plan=stamp,
                size=len(menu["options"]),
                counts=menu["counts"],
            )
        records[name] = out
    return key, records


def process(base, root, receipt, workers, verify=False):
    folder = root / "menus"
    plan = ids.write(folder / "protocol.json", protocol(receipt))[ids.DIGEST]
    parents = panels.roster(root / "enroll", receipt)
    args = [
        (base, root, plan, k, v, verify)
        for k, v in sorted(parents.items(), reverse=verify)
    ]
    results = {}
    with ProcessPoolExecutor(workers) as pool:
        for key, jobs in pool.map(generate, args):
            results[key] = jobs
            print(
                key,
                {n: v.get("size", v["action"]) for n, v in jobs.items()},
                flush=True,
            )
    if ids.content_hash(protocol(receipt)) != plan or results.keys() != parents.keys():
        raise ValueError("Changed menu or cohort")
    index = ids.write(folder / "index.json", {"plan": plan, "pools": results})[
        ids.DIGEST
    ]
    if verify:
        ids.write(folder / "masked.json", {"index": index})
    return index


def load(root: Path, receipt: str):
    folder = root / "menus"
    index = ids.read(folder / "index.json", receipt)
    ids.read(folder / "masked.json", ids.content_hash({"index": receipt}))
    plan = ids.read(folder / "protocol.json", index["plan"])
    enrollment = plan["enrolled"]
    if ids.content_hash(protocol(enrollment)) != index["plan"]:
        raise ValueError("Changed construction procedure")
    parents = panels.roster(root / "enroll", enrollment)
    if index["pools"].keys() != parents.keys() or any(
        parents[k]["jobs"] != {n: v["roles"] for n, v in d.items()}
        for k, d in index["pools"].items()
    ):
        raise ValueError("Wrong intervention assignments")
    return parents, index["pools"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("enroll")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    with _lock(a.root / "menus"):
        print(process(a.base, a.root, a.enroll, a.workers, a.verify))
