"""Continue independently verified T2 endpoints when a numerical rate cap binds."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import adaptive_revision as adaptive
from autoformalism.staged_topology import content_hash
from scripts import report_revision_feasibility as support
from scripts import retry_revision_rates as retry
from scripts import run_revision_feasibility as pilot
from scripts import run_revision_search as search
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-adaptive-revision-20261213-v2")
SEARCH = "ce34c75ca7ac619fbcc5e9d6b9875423e2fa9393e161f108eb62fcbb6697cde1"
RETRY = "3d3e1bb77fcd76dd38c2ae1c971c8e77f7ab714a99f417aed01c7a37b12fdd1c"
STEPS = (4, 8, 16, 32)
LIMIT = 1500
ARMS = ("fixed", "adaptive")


def identity() -> dict:
    return retry.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(adaptive.__file__), Path(support.__file__))
    }


def _starts(key, first, extra, manifest, frozen):
    """Recover the correct distinct per-start vectors, including the D-33 restart."""
    policy, arm, review = support.endpoint(first, extra)
    if not any(b["at_bound"] for b in review["branches"]):
        return None
    shots = []
    for i, attempt in enumerate(arm["attempts"]):
        if attempt["retained_stage"] != 1 or not attempt["terminal_matches"]:
            raise ValueError("Expected two retained solver endpoints")
        if extra is None or extra["actions"][i] == ["keep"]:
            shot = retry.assessment._verify(pilot.ROOT, manifest, f"{key}-{i}-resolved")
        else:
            name = f"{key}-{i}-{policy}"
            record = sealed_read(retry.ROOT / "runs" / f"{name}.json")
            shot = record["result"]
            if (
                record["upstream"] != content_hash([frozen["plan"], name])
                or content_hash(shot) != extra["trials"][f"{i}-{policy}"]
            ):
                raise ValueError("Different retry endpoint")
        if shot["bound"] != 2 or not shot["terminal"]:
            raise ValueError("Unexpected previous integration limit")
        shots.append(shot)
    if (
        len(shots) != 2
        or shots[0]["parameters"] == shots[1]["parameters"]
        or shots[arm["start_index"]]["parameters"] != arm["fit"]["parameters"]
    ):
        raise ValueError("Inconsistent independent starts")
    return shots


def intake():
    """Check frozen model requests and rows, separately fingerprint the new solver."""
    setup, jobs, tasks = search.intake()
    old = sealed_read(search.ROOT / "search-plan.json")
    base = sealed_read(pilot.ROOT / "frozen.json")
    plan = sealed_read(pilot.ROOT / "assessment-plan.json")
    manifest = sealed_read(pilot.ROOT / "search.json")
    frozen = sealed_read(retry.ROOT / "frozen.json")
    if (
        old["artifact_sha256"] != SEARCH
        or old != setup | {"code": old["code"], "artifact_sha256": SEARCH}
        or base["plan"] != plan["artifact_sha256"]
        or plan["search"] != manifest["artifact_sha256"]
        or frozen["artifact_sha256"] != RETRY
    ):
        raise ValueError("Unexpected source study")
    first = support._fits(pilot.ROOT, retry.SOURCE)
    retries = support._fits(retry.ROOT, RETRY)
    cohort = {}
    for key, result in first.items():
        shots = _starts(key, result, retries.get(key), manifest, frozen)
        if not shots:
            continue
        inputs = jobs[key]
        _, item, rows = inputs
        ids = [row["trajectory_id"] for row in rows]
        if (
            item["task"] != "t2-easy"
            or ids != result["fit_ids"]
            or len(ids) != 12
            or set(ids).intersection(setup["omitted"][item["panel"]])
        ):
            raise ValueError("Different fitting membership")
        cohort[key] = (inputs, shots)
    if len(cohort) != 3:
        raise ValueError("Changed boundary cohort")
    return cohort, setup["omitted"], tasks


def _job(args):
    root, digest, key, inputs, start, previous, arm = args
    obj = search.prepare(*inputs, search.SETTINGS["seed"])
    records = {}
    for steps in STEPS:
        name = f"{key}-{start}-{arm}-{steps}"
        upstream = content_hash([digest, name, previous])
        if (root / "search.json").exists() and not (
            root / "runs" / f"{name}.json"
        ).is_file():
            raise ValueError("Missing frozen stage")
        shot = checkpoint(
            root / "runs",
            name,
            upstream,
            partial(
                adaptive.stage,
                obj,
                inputs[1],
                previous,
                steps,
                LIMIT,
                release=arm == "adaptive",
            ),
        )
        records[name] = sealed_read(root / "runs" / f"{name}.json")["artifact_sha256"]
        action = adaptive.disposition(shot, STEPS[-1])
        print(name, action, shot["calls"], shot["rate"], shot["loss"], flush=True)
        if action != "refine":
            break
        previous = shot
    return records


def run(root: Path, workers: int) -> dict:
    """Resume a matched control and grid continuation with one checkpoint per stage."""
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1 to 12 workers")
    with _lock(root):
        jobs, omitted, _ = intake()
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "adaptive-revision-1",
                "source": [SEARCH, retry.SOURCE, RETRY],
                "code": identity(),
                "omitted": omitted,
                "steps": list(STEPS),
                "calls_per_stage": LIMIT,
                "arms": list(ARMS),
                "initial": {k: content_hash(v[1]) for k, v in jobs.items()},
            },
        )
        digest = plan["artifact_sha256"]
        queue = [
            (root, digest, key, inputs, i, shot, arm)
            for arm in reversed(ARMS)
            for key, (inputs, shots) in jobs.items()
            for i, shot in enumerate(shots)
        ]
        with ProcessPoolExecutor(workers) as pool:
            runs = {k: v for group in pool.map(_job, queue) for k, v in group.items()}
        if plan["code"] != identity():
            raise ValueError("Changed study during fitting")
        return sealed_write(root / "search.json", {"plan": digest, "runs": runs})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
