"""Freeze a full roster with research freeze 3 before seeing prediction designs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.llm.staged_topology import atomic_json
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write

from . import blind, challenge, frozen, locks, release


def identity():
    return {
        "entry": locks.revision("blind", "challenge", "final_transfer"),
        "frozen": frozen.implementation(),
    }


def _fit(job):
    root, path, case, info = job
    folder = blind._packet(path, case, info)
    prompt, train = release.packet(folder)
    item = frozen.fit(root / case, prompt, train)
    if item["mode"] != "portable":
        raise ValueError("Transfer assessment requires portable contracts")
    return {
        "decision": item["artifact_sha256"],
        "training_ids": [r["trajectory_id"] for r in train],
        **{k: item[k] for k in ("route", "engine", "reason", "action")},
    }


def freeze(root: Path, path: Path, digest: str, workers: int):
    """No prediction schedule or omitted measurement enters this stage."""
    cases = challenge.protocol(path, digest)
    code = identity()
    plan = locks.pin(root, {"protocol": digest, "alternative": 0}, code)
    jobs = [(root, path, k, v) for k, v in sorted(cases.items())]
    decisions = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, d in zip(jobs, pool.map(_fit, jobs), strict=True):
            decisions[job[2]] = d
            print(job[2], d["engine"], d["route"], d["action"], flush=True)
    if identity() != code or cases != challenge.protocol(path, digest):
        raise ValueError("Changed release or study")
    return sealed_write(root / "locked.json", {"plan": plan, "decisions": decisions})


def issue(root: Path, path: Path):
    """Keep all failures and abstentions. No replacement after a failed forecast."""
    plan = sealed_read(root / "plan.json")
    locked = sealed_read(root / "locked.json")
    cases = challenge.protocol(path, plan["config"]["protocol"])
    if (
        locked["plan"] != plan["artifact_sha256"]
        or plan["code"] != identity()
        or plan["config"]["alternative"] != 0
        or cases.keys() != locked["decisions"].keys()
    ):
        raise ValueError("Changed decisions")
    issued, states = {}, {}
    for case, info in sorted(cases.items()):
        blind._packet(path, case, info)
        decision = locked["decisions"][case]
        model = sealed_read(root / case / "export.json")
        if decision["decision"] != model["artifact_sha256"]:
            raise ValueError("Changed choice")
        events = challenge._inputs(path, case, info, decision)
        issued[case] = dict.fromkeys(events)
        states[case] = dict.fromkeys(events, "abstained")
        if decision["route"] == "abstain":
            continue
        for key, event in events.items():
            try:
                (issued[case][key],) = frozen.predict(model, [event])
                states[case][key] = "forecast"
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                states[case][key] = "failed: " + type(exc).__name__
    p = root / "predictions.json"
    if p.exists():
        if release.read_json(p) != issued:
            raise ValueError("Different submitted predictions")
    else:
        atomic_json(p, issued)
    if identity() != plan["code"]:
        raise ValueError("Changed code during forecast")
    return sealed_write(
        root / "receipt.json",
        {
            "lock": locked["artifact_sha256"],
            "sha256": blind.digest(p),
            "statuses": states,
        },
    )


def run(root: Path, path: Path, digest: str, workers: int = 1):
    with _lock(root):
        freeze(root, path, digest, workers)
        return issue(root, path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--challenge", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.challenge, args.sha256, args.workers)["sha256"])
