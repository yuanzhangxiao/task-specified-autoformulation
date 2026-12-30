"""Compare protected and broader function turns on verified training decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.function_revision import trials
from scripts.scratch_transfer import paired, study, training

from . import arms, enrollment


def _complete(
    j: paired.Job, root: Path, item: dict, origin: str, prepared: dict, verify: bool
) -> dict:
    dest = root / "fits" / j.name
    info = enrollment.inspect(j, item, dest, origin, True)
    request = p.digest(info.question) if info.question else None
    if prepared != {
        "screen": info.preflight,
        "request": request,
        "scope": info.where.details["scope"],
        "route": info.where.details["diagnostic"],
    }:
        raise ValueError("Changed pre-intervention assessment")
    setup = {"screen": info.preflight, "request": request, "previous": item["receipt"]}

    def fit(cached):
        response = enrollment.language(root, dest, info, cached)
        work = p.save(
            dest / "assignment.json",
            setup | {"replies": response["replies"] if response else None},
            verify=cached,
        )
        ledger = trials.Ledger(info.problem, dest, work, cached)
        result = arms.run(ledger, info.where, info.library, response)
        tag = p.save(dest / "result.json", result, verify=cached)
        models = {}
        for key, record in result["decisions"].items():
            name = f"{key}.s{j.rep}"
            decision = {
                "result": tag,
                "arm": name,
                "packet": j.packet.name,
                "inputs": j.commitment,
                "selected": record["selected"],
                "supported": record["supported"],
            }
            models[name] = p.save(
                dest / "models" / (key + ".json"), decision, verify=cached
            )
        return {"models": models, "result": tag, "assignment": work}

    receipt = training.timed(dest, "comparison", setup, fit, verify)
    return {"work": receipt["receipt"], **receipt["result"]}


def _pending(j: paired.Job, root: Path, entry: dict) -> bool:
    if (root / "fits" / j.name / "work/comparison/complete.json").exists():
        return False
    plan = entry["request"]
    return not plan or (root / "transfers/extra/cache" / plan / "timing.json").is_file()


def finish(
    panel: Path,
    reference: Path,
    root: Path,
    pin: str,
    workers: int,
    *,
    worker_pin: str | None = None,
    verify=False,
    ready_only=False,
):
    report = p.load(root / "prepared.json", pin)
    origin = p.load(root / "origin.json", report["origin"])
    original, jobs = enrollment.parents(panel, reference, origin["previous"])
    screens = report["screens"]
    tasks = [j for j in jobs if j.rep is not None]
    if (
        origin["method"] != enrollment.version()
        or origin["arms"] != enrollment.registered()
        or origin["manifest"] != original["manifest"]
        or set(screens) != {j.name for j in tasks}
        or report["plans"]
        != {k: x["request"] for k, x in screens.items() if x["request"]}
    ):
        raise ValueError("Changed protected comparison")
    service = None
    if ready_only:
        if verify or worker_pin:
            raise ValueError("Cannot seal partial work")
        tasks = [j for j in tasks if _pending(j, root, screens[j.name])]
    else:
        service = study.receipts(
            root / "transfers/extra", pin, report["plans"], worker_pin
        )
    if verify:
        tasks.reverse()
    done = study.run_jobs(
        _complete,
        tasks,
        lambda j: (
            root,
            original["jobs"][j.name],
            report["origin"],
            screens[j.name],
            verify,
        ),
        workers,
    )
    if ready_only:
        return {"new": len(done), "planned": len(screens)}
    combined = {}
    for j in jobs:
        base = original["jobs"][j.name]
        models = base["models"].copy()
        if j.rep is None:
            enrollment.original(j, base)
        else:
            addition = done[j.name]["models"]
            if set(addition) != {f"{arm}.s{j.rep}" for arm in arms.ADDITIONAL}:
                raise ValueError("Missing paired method")
            models.update(addition)
        combined[j.name] = {
            "models": models,
            "extension": done.get(j.name),
            "original": base["receipt"],
        }
    if enrollment.version() != origin["method"]:
        raise ValueError("Treatment changed during training")
    lock = {
        "arms": origin["arms"],
        "manifest": origin["manifest"],
        "base": origin["previous"],
        "enrollment": original["enrollment"],
        "prepared": pin,
        "replies": service,
        "jobs": combined,
        "method": origin["method"],
    }
    final = root / "training/lock.json"
    draft = final.with_name("ready.json")
    tag = p.save(draft, lock, verify=verify)
    if verify and p.save(final, lock) != tag:
        raise ValueError("Changed training lock")
    return {
        "verified": verify,
        "training": tag,
        "raw_sha256": p.sha(final if verify else draft),
        "models": sum(len(x["models"]) for x in combined.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=["prepare", "finish"])
    for key in ("panel", "reference", "root"):
        parser.add_argument(key, type=Path)
    parser.add_argument("pin")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-pin")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--ready-only", action="store_true")
    a = parser.parse_args()
    settings = (a.panel, a.reference, a.root, a.pin, a.workers)
    if a.stage == "prepare":
        if a.worker_pin or a.ready_only:
            parser.error("Preparation precedes any new calls")
        value = enrollment.prepare(*settings, verify=a.verify)
    else:
        value = finish(
            *settings, worker_pin=a.worker_pin, verify=a.verify, ready_only=a.ready_only
        )
    print(json.dumps(value, sort_keys=True))


if __name__ == "__main__":
    main()
