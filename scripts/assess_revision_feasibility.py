"""Freeze all continuation comparisons and then replay omitted training events."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import revision_qualification as qualification
from autoformalism.staged_topology import content_hash
from scripts import assess_revision_recovery as study
from scripts import run_revision_feasibility as runner
from scripts.run_public_cstr_discovery import checkpoint


def identity() -> dict:
    path = Path(__file__)
    return runner.identity() | {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
    }


def _verify(root, manifest, name):
    record = sealed_read(root / "runs" / f"{name}.json")
    if record["artifact_sha256"] != manifest["runs"][name] or record[
        "upstream"
    ] != content_hash([manifest["plan"], name]):
        raise ValueError("Different branch receipt")
    return record["result"]


def evaluate(inputs, obj, prior, shots):
    """Keep each independent start eligible and verify the physical terminal point."""
    _, item, _ = inputs
    branches = []
    runs = []
    rate = runner.coordinates.identify(obj)
    for shot in shots:
        runs.append([{"parameters": shot["initial"], "calls": 0}, shot])
        record = qualification._arm(obj, item, "protected", [runs[-1]], None)
        x = obj.engine.vector(record["fit"]["parameters"])
        branches.append(
            {
                "passed": record["passed"],
                "reasons": record["reasons"],
                "rate": rate.value(x),
                "at_bound": shot["bound"] is not None
                and abs(rate.value(x) - shot["bound"]) < 1e-6,
                "loss": record["loss"],
                "timing": study._timing(inputs, record),
                "pair_rmse": record["metrics"]["pairs"][0]["rmse"],
                "readout": shot["readout"],
                "failures": shot["failures"],
                "rollout_attempts": shot["calls"] * shot["rollouts_per_call"],
            }
        )
    fit = qualification._arm(obj, item, "protected", runs, None)
    decision = study.decision(prior, fit, branches)
    old = prior["metrics"]["by_event"]
    new = fit["metrics"]["by_event"]
    if old.keys() != new.keys():
        raise ValueError("Changed event membership")
    return fit, {
        **decision,
        "branches": branches,
        "event_regressions": sorted(k for k in old if new[k] > 1.1 * old[k] + 1e-12),
    }


def select(arms: dict, reviews: dict) -> str:
    """Numerical comparison only. Do not feed omitted scores back to the fitter."""
    choices = [
        (arms[name]["loss"], name)
        for name, decision in reviews.items()
        if decision["both_responses_stable"]
    ]
    return min(choices)[1] if choices else "prior"


def _fit(case, records):
    inputs, prior, sources = case
    _, item, rows = inputs
    obj = runner.search.prepare(*inputs, runner.search.SETTINGS["seed"])
    arms = {"prior": prior}
    reviews = {}
    for policy in runner.fitting.POLICIES:
        shots = records[policy]
        if any(
            shot["initial"] != source["initial"]
            for shot, source in zip(shots, sources, strict=True)
        ):
            raise ValueError("Changed continuation vector")
        arms[policy], reviews[policy] = evaluate(inputs, obj, prior, shots)
    return {
        "fit_ids": [r["trajectory_id"] for r in rows],
        "form": item["form"],
        "parent_id": item["parent_id"],
        "diagnostics": records["diagnose"],
        "arms": arms,
        "reviews": reviews,
        "selected": select(arms, reviews),
    }


def _job(args):
    root, digest, manifest, key, case = args
    records = {
        policy: [_verify(root, manifest, f"{key}-{i}-{policy}") for i in (0, 1)]
        for policy in ("diagnose", *runner.fitting.POLICIES)
    }
    checkpoint(
        root / "fits", key, content_hash([digest, key]), partial(_fit, case, records)
    )
    return key, sealed_read(root / "fits" / f"{key}.json")["artifact_sha256"]


def run(root: Path, workers: int) -> dict:
    """Require the exact search, fitting rows and audit rules before qualification."""
    manifest = runner.run(root, workers)
    with _lock(root):
        cases, tasks, omitted = runner.intake()
        source = sealed_read(root / "plan.json")
        if (
            manifest["plan"] != source["artifact_sha256"]
            or source["code"] != runner.identity()
        ):
            raise ValueError("Changed study")
        plan = sealed_write(
            root / "assessment-plan.json",
            {
                "protocol": "training-revision-feasibility-review-1",
                "search": manifest["artifact_sha256"],
                "omitted": omitted,
                "code": identity(),
            },
        )
        if (root / "frozen.json").exists() and any(
            not (root / "fits" / f"{k}.json").exists() for k in cases
        ):
            raise ValueError("Missing sealed assessment")
        queue = [
            (root, plan["artifact_sha256"], manifest, k, v) for k, v in cases.items()
        ]
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(pool.map(_job, queue))
        if identity() != plan["code"]:
            raise ValueError("Changed audit sources")
        frozen = sealed_write(
            root / "frozen.json",
            {
                "plan": plan["artifact_sha256"],
                "fits": fits,
            },
        )
        print("All training comparisons sealed. Replaying omissions.", flush=True)
        jobs = {k: v[0] for k, v in cases.items()}
        return study.prior._assess(root, plan, jobs, tasks, dict.fromkeys(jobs), frozen)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=runner.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
