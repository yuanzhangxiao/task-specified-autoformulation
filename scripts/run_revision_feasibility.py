"""Compare continuation strategies on the ten unresolved training-only T2 cases."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import feasible_readout as readout
from autoformalism.research import revision_feasibility as fitting
from autoformalism.research import revision_rate_coordinates as coordinates
from autoformalism.research import revision_stop_diagnostics as diagnostics
from autoformalism.staged_topology import content_hash
from scripts import assess_revision_recovery as study
from scripts import run_revision_recovery as recovery
from scripts import run_revision_search as search
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-revision-feasibility-20261213")
SOURCE = "2253298faf982731e975406f2a45d14e155fd1b6f98c11cf04a52d265c8d0c6f"
REVIEWED = "a25910823041e58de97e281504523d00795136cbe7e13fcb4def6a6955ba92a1"
LIMIT = 2000


def identity() -> dict:
    modules = (readout, fitting, coordinates, diagnostics)
    return study.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), *(Path(m.__file__) for m in modules))
    }


def _branch(key: str, i: int, arm: dict, saved: dict, manifest: dict) -> dict:
    """Locate each branch's own retained vector and last numerical attempt."""
    name = f"{key}-{i}"
    record = sealed_read(recovery.ROOT / "runs" / f"{name}.json")
    if (
        record["artifact_sha256"] != manifest["runs"][name]
        or record["upstream"] != content_hash([manifest["plan"], name])
        or record["result"]["index"] != i
    ):
        raise ValueError("Changed recovery branch")
    shots = saved["policies"]["protected"][i] + record["result"]["stages"]
    last = shots[-1]
    return {
        "initial": shots[arm["attempts"][i]["retained_stage"]]["parameters"],
        "endpoint": (last.get("terminal") or last)["parameters"],
        "stop": last["stop"],
        "terminal": bool(last.get("terminal")),
    }


def intake() -> tuple:
    """Authenticate fitting receipts without reading the omitted forecast summaries."""
    setup, jobs, tasks = search.intake()
    root = recovery.ROOT
    frozen = sealed_read(root / "frozen.json")
    plan = sealed_read(root / "assessment-plan.json")
    manifest = sealed_read(root / "search.json")
    prior = sealed_read(root / "plan.json")
    base = sealed_read(search.ROOT / "frozen.json")
    review = sealed_read(search.ROOT / "plan.json")
    original = sealed_read(search.ROOT / "search.json")
    old = sealed_read(search.ROOT / "search-plan.json")
    if (
        frozen["artifact_sha256"] != SOURCE
        or frozen["plan"] != plan["artifact_sha256"]
        or plan["search"] != manifest["artifact_sha256"]
        or manifest["plan"] != prior["artifact_sha256"]
        or prior["source"] != recovery.FROZEN
        or prior["source"] != base["artifact_sha256"]
        or base["plan"] != review["artifact_sha256"]
        or review["search"] != original["artifact_sha256"]
        or original["plan"] != old["artifact_sha256"]
        or old != setup | {"code": old["code"], "artifact_sha256": original["plan"]}
        or plan["code"] | {recovery.CHECKS: REVIEWED} != study.identity()
    ):
        raise ValueError("Changed fitting inputs or qualification dependency")
    cases = {}
    for key in sorted(frozen["fits"]):
        record = sealed_read(root / "fits" / f"{key}.json")
        if record["artifact_sha256"] != frozen["fits"][key]:
            raise ValueError("Changed fitting record")
        result = record["result"]
        arm = result["arms"]["continued"]
        if arm["reliable"]:
            continue
        saved = recovery._record("search", key, original)
        contract, item, train = jobs[key]
        ids = [r["trajectory_id"] for r in train]
        if (
            item["task"] != "t2-easy"
            or item["start"] != "cold"
            or saved["fit_data_sha256"] != content_hash(train)
            or ids != result["fit_ids"]
            or len(ids) != 12
            or set(ids).intersection(setup["omitted"][item["panel"]])
            or not arm["passed"]
            or result["selected"] != "continued"
        ):
            raise ValueError("Unrecognized training panel")
        branches = [_branch(key, i, arm, saved, manifest) for i in range(2)]
        if branches[0]["initial"] == branches[1]["initial"]:
            raise ValueError("Duplicated recovery point")
        cases[key] = ((contract, item, train), arm, branches)
    if len(cases) != 10:
        raise ValueError("Incomplete unresolved cohort")
    return cases, tasks, setup["omitted"]


def _trial(inputs, branch, policy):
    obj = search.prepare(*inputs, search.SETTINGS["seed"])
    e = obj.engine
    if policy == "diagnose":
        x = e.vector(branch["endpoint"])
        rate = coordinates.identify(obj)
        return diagnostics.diagnose(obj, {"parameters": branch["endpoint"]}) | {
            "stop": branch["stop"],
            "terminal": branch["terminal"],
            "rate": rate.value(x),
            "sensitivity": coordinates.coupling(obj, rate, x)
            if rate.value(x) > rate.maximum
            else None,
        }
    model = fitting.Projected(obj)
    x = e.vector(branch["initial"])
    shot = model.solve(x, policy, LIMIT)
    return shot | {
        "initial": branch["initial"],
        "rollouts_per_call": len(e.rows) if policy == "control" else len(model.records),
        "readout": model.readout.stats,
        "bound": model.rate.maximum if policy in ("resolved", "ratio") else None,
    }


def _job(args):
    dest, digest, key, case, index, policy = args
    inputs, _, branches = case
    name = f"{key}-{index}-{policy}"
    checkpoint(
        dest,
        name,
        content_hash([digest, name]),
        partial(_trial, inputs, branches[index], policy),
    )
    return name, sealed_read(dest / f"{name}.json")["artifact_sha256"]


def run(root: Path, workers: int) -> dict:
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1 to 12 workers")
    with _lock(root):
        cases, _, _ = intake()
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "training-revision-feasibility-1",
                "source": SOURCE,
                "cases": sorted(cases),
                "limit": LIMIT,
                "policies": list(fitting.POLICIES),
                "code": identity(),
            },
        )
        queue = [
            (root / "runs", plan["artifact_sha256"], key, case, i, policy)
            for policy in ("diagnose", *fitting.POLICIES)
            for key, case in cases.items()
            for i in range(2)
        ]
        if (root / "search.json").exists() and any(
            not (dest / f"{key}-{i}-{policy}.json").exists()
            for dest, _, key, _, i, policy in queue
        ):
            raise ValueError("Missing sealed record")
        print(f"Verified {len(cases)} training panels and both starts", flush=True)
        results = {}
        with ProcessPoolExecutor(workers) as pool:
            for n, (name, sha) in enumerate(pool.map(_job, queue), 1):
                results[name] = sha
                if n % 10 == 0:
                    print(f"Saved {n}/{len(queue)}", flush=True)
        if plan["code"] != identity():
            raise ValueError("Numerical sources changed")
        return sealed_write(
            root / "search.json",
            {
                "plan": plan["artifact_sha256"],
                "runs": results,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
