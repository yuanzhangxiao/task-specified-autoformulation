"""Schedule matched training only. No future schedules or targets enter this module."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_comparison import batch

from . import paired, registry, training
from .paired import Job


def schedule(base: Path, root: Path, enrollment: str) -> tuple[dict, list[Job]]:
    entry, data = registry.enrolled(base, root, enrollment)
    jobs = []
    for case, item in data.items():
        packet, request = registry.public_paths(base, item)
        for rep in (None, *registry.REPS):
            initial = None if rep is None else entry["plans"][f"{case}/s{rep}"]
            jobs.append(
                Job(
                    root,
                    packet,
                    request,
                    case,
                    rep,
                    enrollment,
                    initial,
                    entry["cases"][case],
                )
            )
    return entry, jobs


def receipts(folder: Path, origin: str, plans: dict, pin: str | None) -> dict | None:
    """Verify both the detached worker's receipt pin and each attempt."""
    if not plans and not pin:
        return None
    if not pin or not plans:
        raise ValueError("Missing or surplus batch")
    bundle = p.load(folder / "bundle.json")
    if bundle["protocol"] != origin or bundle["roster"] != {
        s: s for s in set(plans.values())
    }:
        raise ValueError("Unexpected batch")
    record = p.load(folder / "received.json", pin)
    tag = p.digest(bundle)
    if (
        tag != record["bundle"]
        or set(record["records"]) != set(plans.values())
        or batch.run(folder, tag, False) != pin
    ):
        raise ValueError("Bad service receipts")
    return {"bundle": tag, "received": pin}


def run_jobs(func, jobs: list[Job], args, workers: int) -> dict:
    """Map fixed independent jobs. Final ordering never depends on completion order."""
    if not (1 <= workers <= 6):
        raise ValueError("Use one to six CPU workers")
    if workers == 1:
        return {j.name: func(j, *args(j)) for j in jobs}
    done = {}
    errors = []
    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(func, j, *args(j)): j.name for j in jobs}
        for future in futures.as_completed(pending):
            name = pending[future]
            try:
                done[name] = future.result()
                print("complete", name, len(done), "of", len(jobs), flush=True)
            except Exception as exc:
                errors.append(exc)
                print("error", name, type(exc).__name__, flush=True)
    if errors:
        raise RuntimeError(f"Unfinished jobs: {len(errors)}") from errors[0]
    return dict(sorted(done.items()))


def screen(
    base: Path,
    root: Path,
    enrollment: str,
    worker_pin: str | None,
    workers: int,
    *,
    ready_only: bool = False,
) -> dict:
    """Overlap fitting with language collection. Partial fits cannot create a batch."""
    entry, jobs = schedule(base, root, enrollment)
    initial = root / "transfers/initial"
    if ready_only:
        ready = [
            j
            for j in jobs
            if not j.receipt.exists()
            and (
                j.initial is None
                or (initial / "cache" / j.initial / "timing.json").is_file()
            )
        ]
        work = run_jobs(paired.screen, ready, lambda _: (False,), workers)
        return {
            "new": len(work),
            "completed": sum(j.receipt.exists() for j in jobs),
            "planned": len(jobs),
        }
    receipt = receipts(initial, enrollment, entry["plans"], worker_pin)
    evidence = run_jobs(paired.screen, jobs, lambda _: (False,), workers)
    plans = {}
    folder = root / "transfers/function"
    for j in jobs:
        _, actions = paired.cached(j, evidence[j.name])
        pending = actions.get("offer", {}).get("result", {}).get("pending")
        if pending:
            plan = p.load(j.home / "successor/language/1/plan.json", pending)
            if batch.put(folder, plan) != pending:
                raise ValueError("Changed invitation")
            plans[j.name] = pending
    tag = p.save(
        root / "screen.json",
        {
            "enrollment": enrollment,
            "code": ids.sha(Path(__file__)),
            "initial": receipt,
            "screens": evidence,
            "plans": plans,
        },
    )
    bundle = registry.bundle(folder, tag, plans) if plans else None
    return {
        "screen": tag,
        "function": bundle,
        "invitations": len(plans),
        "calls": len(set(plans.values())),
        "fits": len(evidence),
    }


def finish(
    base: Path,
    root: Path,
    pin: str,
    worker_pin: str | None,
    workers: int,
    *,
    verify: bool = False,
) -> dict:
    """Publish the only training lock after reverse replay has matched every pair."""
    screen_record = p.load(root / "screen.json", pin)
    enrollment = screen_record["enrollment"]
    entry, jobs = schedule(base, root, enrollment)
    initial = screen_record["initial"]
    if (
        screen_record["code"] != ids.sha(Path(__file__))
        or set(screen_record["screens"]) != {j.name for j in jobs}
        or receipts(
            root / "transfers/initial", enrollment, entry["plans"], initial["received"]
        )
        != initial
    ):
        raise ValueError("Changed study")
    replies = receipts(
        root / "transfers/function", pin, screen_record["plans"], worker_pin
    )
    if verify:
        jobs.reverse()
    results = run_jobs(
        paired.complete,
        jobs,
        lambda j: (screen_record["screens"][j.name], verify),
        workers,
    )
    for j in jobs:
        if set(results[j.name]["models"]) != set(training.arm_names(j.rep)) or p.load(
            j.receipt, screen_record["screens"][j.name]
        )["actions"].get("offer", {}).get("result", {}).get("pending") != screen_record[
            "plans"
        ].get(j.name):
            raise ValueError("Missing or substituted service branch")
    lock = {
        "enrollment": enrollment,
        "manifest": entry["manifest"],
        "screen": pin,
        "function": replies,
        "jobs": results,
        "arms": entry["arms"],
    }
    draft = root / "training" / "ready.json"
    final = draft.with_name("lock.json")
    tag = p.save(draft, lock, verify=verify)
    if verify and p.save(final, lock) != tag:
        raise ValueError("Replay mismatch")
    return {
        "verified": verify,
        "training": tag,
        "raw_sha256": p.sha(final if verify else draft),
        "systems": len(entry["cases"]),
        "models": sum(len(r["models"]) for r in results.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("phase", choices=("screen", "finish"))
    parser.add_argument("panel", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--worker-pin")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ready-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    values = (args.panel, args.root, args.pin, args.worker_pin, args.workers)
    if args.phase == "screen" and not args.verify:
        result = screen(*values, ready_only=args.ready_only)
    elif args.phase == "finish" and not args.ready_only:
        result = finish(*values, verify=args.verify)
    else:
        parser.error("Use --ready-only for screen or --verify for finish")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
