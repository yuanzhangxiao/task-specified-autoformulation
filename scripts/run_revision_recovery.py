"""Recover provisional ordinary T2 starts with the same protected objective."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import revision_recovery as recovery
from autoformalism.staged_topology import content_hash
from scripts import run_revision_search as search
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-revision-recovery-20261212")
FROZEN = "c06bc758a3fb65c2bfc6e00070f5465adad1b26f4c35ac90dc4a62905fbf4af6"
CHECKS = "src/autoformalism/research/discovery_checks.py"
REVIEWED = "c28c35b0580ebe93d2ae2c08a0d5904898ff32cda4ecc546d2da38a71f123194"


def identity() -> dict:
    return search.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(recovery.__file__))
    }


def _record(kind: str, key: str, manifest: dict) -> dict:
    entry = sealed_read(search.ROOT / kind / f"{key}.json")
    if entry["artifact_sha256"] != manifest["fits"][key] or entry[
        "upstream"
    ] != content_hash([manifest["plan"], key]):
        raise ValueError("Different source checkpoint")
    return entry["result"]


def intake() -> tuple:
    """Select using only the frozen fitting receipts, never omitted scores."""
    setup, jobs, tasks = search.intake()
    frozen = sealed_read(search.ROOT / "frozen.json")
    plan = sealed_read(search.ROOT / "plan.json")
    runs = sealed_read(search.ROOT / "search.json")
    old = sealed_read(search.ROOT / "search-plan.json")
    if (
        frozen["artifact_sha256"] != FROZEN
        or frozen["plan"] != plan["artifact_sha256"]
        or plan["search"] != runs["artifact_sha256"]
        or plan["search_plan"] != runs["plan"]
        or runs["plan"] != old["artifact_sha256"]
        or old["code"] | {CHECKS: REVIEWED} != setup["code"]
        or old != setup | {"code": old["code"], "artifact_sha256": runs["plan"]}
    ):
        raise ValueError("Different continuation source")
    cohort = {}
    for key, inputs in jobs.items():
        _, item, rows = inputs
        if item["start"] != "cold" or item["task"] != "t2-easy":
            continue
        result = _record("fits", key, frozen)
        arm = result["arms"]["protected"]
        if not arm["passed"]:
            continue
        if (
            arm["reliable"]
            or result["selected"] != "protected"
            or result["fit_ids"] != [r["trajectory_id"] for r in rows]
            or set(result["fit_ids"]).intersection(setup["omitted"][item["panel"]])
        ):
            raise ValueError("Unexpected provisional fit")
        cohort[key] = (inputs, _record("search", key, runs), arm)
    if len(cohort) != 23:
        raise ValueError("Incomplete provisional cohort")
    return (
        {
            "protocol": "protected-input-recovery-1",
            "source": FROZEN,
            "cases": sorted(cohort),
            "limits": list(recovery.LIMITS),
            "fractions": list(recovery.FRACTIONS),
            "code": identity(),
        },
        cohort,
        tasks,
        setup["omitted"],
    )


def _job(args: tuple) -> tuple[str, str]:
    root, digest, name, index, case = args
    inputs, saved, previous = case

    def compute():
        obj = search.prepare(*inputs, search.SETTINGS["seed"])
        return recovery.recover(obj, saved, previous, index)

    checkpoint(root, name, content_hash([digest, name]), compute)
    return name, sealed_read(root / f"{name}.json")["artifact_sha256"]


def run(root: Path, workers: int) -> dict:
    """Seal one receipt per start. A completed manifest cannot lose records."""
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1 to 12 workers")
    with _lock(root):
        plan, cohort, _, _ = intake()
        digest = sealed_write(root / "plan.json", plan)["artifact_sha256"]
        dest = root / "runs"
        queue = [
            (dest, digest, f"{key}-{i}", i, cohort[key])
            for key in plan["cases"]
            for i in (0, 1)
        ]
        if (root / "search.json").exists() and any(
            not (dest / f"{job[2]}.json").is_file() for job in queue
        ):
            raise ValueError("Missing sealed branch")
        records = {}
        print(f"Verified {len(queue)} branches", flush=True)
        with ProcessPoolExecutor(workers) as pool:
            for n, (key, sha) in enumerate(pool.map(_job, queue), 1):
                records[key] = sha
                if n % 4 == 0:
                    print(f"Recovered {n}/{len(queue)}", flush=True)
        if plan["code"] != identity():
            raise ValueError("Source changed during recovery")
        return sealed_write(root / "search.json", {"plan": digest, "runs": records})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
