"""Verify both recovered starts, seal timing evidence, then score omissions."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.research import meal_revision_metrics as meal
from autoformalism.research import recovery_peak_timing as peaks
from autoformalism.research import revision_qualification as qualification
from autoformalism.staged_topology import content_hash
from scripts import run_revision_fitting as prior
from scripts import run_revision_recovery as runner
from scripts.run_public_cstr_discovery import checkpoint


def identity() -> dict:
    return (
        prior._identity()
        | runner.identity()
        | {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), *(Path(m.__file__) for m in (prior, peaks, meal)))
        }
    )


def decision(old: dict, candidate: dict, branches: list[dict]) -> dict:
    """A stronger timing diagnosis requires the same early doses in two stable fits."""
    if len(branches) != 2 or not old["passed"]:
        raise ValueError("Expected a passing incumbent and two branches")
    keep = candidate["passed"] and candidate["loss"] <= old["loss"]
    stable = keep and candidate["reliable"] and all(b["passed"] for b in branches)
    common = []
    recurring = False
    if stable:
        a, b = [branch["timing"]["groups"] for branch in branches]
        if a.keys() != b.keys():
            raise ValueError("Different observed single-meal groups")
        common = sorted(k for k in a if a[k]["early"] and b[k]["early"])
        recurring = len(common) >= 2 and 2 * len(common) > len(a)
    return {
        "selected": "continued" if keep else "prior",
        "both_responses_stable": stable,
        "agreed_early_doses": common,
        "persistent_early": recurring,
    }


def _timing(inputs: tuple, arm: dict) -> dict | None:
    if not arm["fit"]:
        return None
    contract, item, rows = inputs
    replay = checks.replay(item["spec"], arm["fit"], rows, "train", contract)
    if replay["reasons"]:
        raise ValueError("Endpoint lost replay integrity")
    return peaks.timing(rows, replay["curves"])


def qualify(case: tuple, branches: list[dict]) -> dict:
    """Keep prior checkpoints and independently check both responses."""
    inputs, saved, old = case
    _, item, _ = inputs
    obj = runner.search.prepare(*inputs, runner.search.SETTINGS["seed"])
    full = []
    reviews = []
    for i, (branch, shots) in enumerate(
        zip(branches, saved["policies"]["protected"], strict=True)
    ):
        if (
            branch["index"] != i
            or branch["source_stage"] != old["attempts"][i]["retained_stage"]
            or not branch["stages"]
        ):
            raise ValueError("Continuation branch changed")
        full.append(shots + branch["stages"])
        arm = qualification._arm(obj, item, "protected", [full[i]], None)
        reviews.append(
            {
                "passed": arm["passed"],
                "reasons": arm["reasons"],
                "timing": _timing(inputs, arm),
                "loss": arm.get("loss"),
                "added_calls": sum(s["calls"] for s in branch["stages"]),
                "restarted": branch["source_stage"] is None,
            }
        )
    candidate = qualification._arm(obj, item, "protected", full, None)
    arms = {"prior": old, "continued": candidate}
    return {
        "panel": item["panel"],
        "parent_id": item["parent_id"],
        "form": item["form"],
        "fit_ids": saved["fit_ids"],
        "arms": arms,
        "branches": reviews,
        "prior_timing": _timing(inputs, old),
        **decision(old, candidate, reviews),
    }


def _job(args: tuple) -> tuple[str, str]:
    root, digest, manifest, key, case = args
    branches = []
    for i in (0, 1):
        name = f"{key}-{i}"
        point = sealed_read(root / "runs" / f"{name}.json")
        if manifest["runs"][name] != point["artifact_sha256"] or point[
            "upstream"
        ] != content_hash([manifest["plan"], name]):
            raise ValueError("Different recovery receipt")
        branches.append(point["result"])
    checkpoint(
        root / "fits",
        key,
        content_hash([digest, key]),
        partial(qualify, case, branches),
    )
    return key, sealed_read(root / "fits" / f"{key}.json")["artifact_sha256"]


def run(root: Path, workers: int) -> dict:
    """Finish all fitting decisions before reading any omitted outcomes for scoring."""
    manifest = runner.run(root, workers)
    with _lock(root):
        setup, cohort, tasks, omitted = runner.intake()
        if manifest["plan"] != content_hash(setup):
            raise ValueError("Different cohort")
        plan = sealed_write(
            root / "assessment-plan.json",
            {
                "protocol": "input-recovery-review-1",
                "search": manifest["artifact_sha256"],
                "omitted": omitted,
                "code": identity(),
            },
        )
        if (root / "frozen.json").exists() and any(
            not (root / "fits" / f"{k}.json").exists() for k in cohort
        ):
            raise ValueError("Missing qualification")
        queue = [
            (root, plan["artifact_sha256"], manifest, k, case)
            for k, case in cohort.items()
        ]
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(pool.map(_job, queue))
        if identity() != plan["code"]:
            raise ValueError("Changed source during qualification")
        frozen = sealed_write(
            root / "frozen.json",
            {
                "plan": plan["artifact_sha256"],
                "fits": fits,
            },
        )
        print(
            "Fitting decisions frozen. Replaying omitted training events.", flush=True
        )
        jobs = {k: case[0] for k, case in cohort.items()}
        return prior._assess(root, plan, jobs, tasks, dict.fromkeys(jobs), frozen)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=runner.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
