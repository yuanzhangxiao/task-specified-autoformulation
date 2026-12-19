"""One sealed matched study of graph search breadth and depth."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.llm.staged_topology import atomic_json
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash

from . import allocation, blind, challenge, guard_replay, locks, release


def identity() -> dict:
    return {
        "driver": locks.revision("allocation_transfer", "blind", "challenge"),
        "allocation": allocation.implementation(),
    }


def _fit(job):
    root, folder, name, info = job
    return allocation.fit(
        root / name, *release.packet(blind._packet(folder, name, info))
    )


def freeze(root: Path, folder: Path, digest: str, workers: int = 1) -> dict:
    cases = challenge.protocol(folder, digest)
    code = identity()
    plan = locks.pin(
        root,
        {"protocol": digest, "arms": list(allocation.ARMS), "alternative": 0},
        code,
    )
    tasks = [(root, folder, k, v) for k, v in sorted(cases.items())]
    decisions = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, r in zip(tasks, pool.map(_fit, tasks), strict=True):
            decisions[job[2]] = r
            print("Fitted", len(decisions), "of", len(cases), flush=True)
    if code != identity() or cases != challenge.protocol(folder, digest):
        raise ValueError("Changed allocation method or packets")
    return sealed_write(root / "locked.json", {"plan": plan, "decisions": decisions})


def _check(saved: dict, choices: dict):
    parents = choices["prefix"]["slots"]
    if (
        len(parents) > allocation.PARENTS
        or any(v["slots"][: len(parents)] != parents for v in choices.values())
        or any(len(set(v["slots"])) != len(v["slots"]) for v in choices.values())
    ):
        raise ValueError("Not matched on training fits")
    counts = {len(choices[k]["slots"]) - len(parents) for k in allocation.ARMS[1:]}
    h = min(
        saved["initial_pool"] - len(parents), saved["residual_pool"], allocation.EXTRA
    )
    if counts != {h}:
        raise ValueError("Unequal extra slots")


def issue(root: Path, folder: Path) -> dict:
    lock = sealed_read(root / "locked.json")
    plan = sealed_read(root / "plan.json")
    cases = challenge.protocol(folder, plan["config"]["protocol"])
    if (
        plan["code"] != identity()
        or lock["plan"] != plan["artifact_sha256"]
        or cases.keys() != lock["decisions"].keys()
        or plan["config"]["alternative"] != 0
        or plan["config"]["arms"] != list(allocation.ARMS)
    ):
        raise ValueError("Bad decision lock")
    output = {k: {} for k in allocation.ARMS}
    status = {k: {} for k in allocation.ARMS}
    for name, info in sorted(cases.items()):
        saved = lock["decisions"][name]
        prompt, train = release.packet(blind._packet(folder, name, info))
        if saved["public"] != content_hash(
            [prompt, sorted(train, key=lambda r: r["trajectory_id"])]
        ):
            raise ValueError("Training packet changed")
        choices = {k: allocation.read(root / name, saved, k) for k in allocation.ARMS}
        _check(saved, choices)
        designs = challenge._inputs(folder, name, info, saved)
        for arm, m in choices.items():
            values = output[arm][name] = dict.fromkeys(designs)
            results = status[arm][name] = dict.fromkeys(designs, "abstained")
            if saved["choices"][arm]["route"] == "abstain":
                continue
            for key, event in designs.items():
                try:
                    values[key] = guard_replay.singleton(m, m["model"], 0, event)
                    results[key] = "forecast"
                except guard_replay.FAILURES as exc:
                    results[key] = "failed: " + type(exc).__name__
    signatures = {}
    if identity() != plan["code"]:
        raise ValueError("Changed code at prediction")
    for k, rows in output.items():
        p = root / (k + ".json")
        if p.exists():
            if release.read_json(p) != rows:
                raise ValueError("Changed forecasts")
        else:
            atomic_json(p, rows)
        signatures[k] = blind.digest(p)
    return sealed_write(
        root / "receipt.json",
        {"lock": lock["artifact_sha256"], "sha256": signatures, "statuses": status},
    )


def run(root: Path, folder: Path, digest: str, workers: int = 1) -> dict:
    with _lock(root):
        freeze(root, folder, digest, workers)
        return issue(root, folder)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--identity", action="store_true")
    for k in ("root", "challenge"):
        cli.add_argument("--" + k, type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    if args.identity:
        print(content_hash(identity()))
    elif args.root and args.challenge and args.sha256:
        print(run(args.root, args.challenge, args.sha256, args.workers)["sha256"])
    else:
        cli.error("Specify --root --challenge --sha256")
