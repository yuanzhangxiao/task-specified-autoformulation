"""Recheck both starts on a common grid, freeze fits and replay training omissions."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import revision_qualification as qualification
from autoformalism.research.revision_rate_coordinates import identify
from autoformalism.staged_topology import content_hash
from scripts import assess_revision_recovery as review
from scripts import run_adaptive_revision as runner
from scripts.run_public_cstr_discovery import checkpoint


def _history(root, manifest, key, i, shot, arm):
    """Bind every stage to the entire prior start, including its solver stop."""
    result = []
    for steps in runner.STEPS:
        name = f"{key}-{i}-{arm}-{steps}"
        row = sealed_read(root / "runs" / f"{name}.json")
        if (
            row["artifact_sha256"] != manifest["runs"][name]
            or row["upstream"] != content_hash([manifest["plan"], name, shot])
            or row["result"]["grid"] != [steps, steps * 2]
        ):
            raise ValueError("Broken continuation chain")
        shot = row["result"]
        result.append(shot)
        if runner.adaptive.disposition(shot, runner.STEPS[-1]) != "refine":
            break
    return result


def _verify(obj, inputs, shots):
    """Recompute terminal and retained replays with identical solver accuracy."""
    e = obj.engine
    rate = identify(obj)
    runs = []
    details = []
    for shot in shots:
        case = shot.copy()
        if shot["terminal"]:
            case["terminal"] = {"parameters": shot["terminal"]["parameters"]}
            e.replay(case["terminal"])
        runs.append([case])
        record = qualification._arm(obj, inputs[1], "protected", [[case]], None)
        row = {"passed": record["passed"], "reasons": record["reasons"]}
        if record["passed"]:
            x = e.vector(record["fit"]["parameters"])
            k = rate.value(x)
            features = record["audit"]["features"]
            effects = features["remove_meal_rate_g_per_min"].values()
            row.update(
                rate=k,
                gain_over_rate=(x[list(rate.gains)] / k).tolist(),
                at_bound=runner.adaptive.near_bound(k, shot["bound"]),
                bound=shot["bound"],
                grid_gap=features["grid_gap"],
                no_meal_minimum=min(
                    r["minimum_counterfactual_component"] for r in effects
                ),
                timing=review._timing(inputs, record),
                loss=record["loss"],
                nmse=record["metrics"]["nmse"],
            )
        details.append(row)
    return qualification._arm(obj, inputs[1], "protected", runs, None), details


def _trace(history):
    return [
        {
            field: s[field]
            for field in (
                "grid",
                "rate",
                "bound",
                "loss",
                "nmse",
                "calls",
                "passed",
                "grid_gap",
                "failures",
                "rollouts_per_call",
                "stop",
                "attempt",
            )
        }
        for s in history
    ]


def _fit(inputs, prior, histories):
    obj = runner.search.prepare(*inputs, runner.search.SETTINGS["seed"])
    obj.engine.set_resolution(runner.STEPS[-1])
    arms, reviews = {}, {}
    for arm in ["prior", *runner.ARMS]:
        shots = prior if arm == "prior" else [seq[-1] for seq in histories[arm]]
        fit, branches = _verify(obj, inputs, shots)
        arms[arm] = fit
        base = arms["prior"]
        if not base["passed"]:
            raise ValueError("Prior fit failed replay on the common audit grid")
        audit = review.decision(base, fit, branches)
        audit.pop("selected")
        changes = None
        if fit["passed"]:
            old = base["metrics"]["by_event"]
            new = fit["metrics"]["by_event"]
            changes = sorted(k for k in old if new[k] > 1.1 * old[k] + 1e-12)
        reviews[arm] = audit | {
            "branches": branches,
            "event_regressions": changes,
            "rate_resolved": audit["both_responses_stable"]
            and not any(b["at_bound"] for b in branches),
        }
    choices = ["prior"] + [
        arm for arm in runner.ARMS if reviews[arm]["both_responses_stable"]
    ]
    return {
        "fit_ids": [r["trajectory_id"] for r in inputs[2]],
        "arms": arms,
        "reviews": reviews,
        "lowest_stable_loss": min(choices, key=lambda k: arms[k]["loss"]),
        "traces": {a: [_trace(h) for h in seqs] for a, seqs in histories.items()},
        "stops": {
            a: [runner.adaptive.disposition(h[-1], runner.STEPS[-1]) for h in seqs]
            for a, seqs in histories.items()
        },
    }


def _job(args):
    root, digest, manifest, key, (inputs, prior) = args
    histories = {
        arm: [_history(root, manifest, key, i, p, arm) for i, p in enumerate(prior)]
        for arm in runner.ARMS
    }
    checkpoint(
        root / "fits",
        key,
        content_hash([digest, key]),
        partial(_fit, inputs, prior, histories),
    )
    return key, sealed_read(root / "fits" / f"{key}.json")["artifact_sha256"]


def identity():
    return runner.identity() | {
        Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }


def run(root: Path, workers: int) -> dict:
    manifest = runner.run(root, workers)
    with _lock(root):
        jobs, omitted, tasks = runner.intake()
        search = sealed_read(root / "plan.json")
        if (
            manifest["plan"] != search["artifact_sha256"]
            or search["code"] != runner.identity()
        ):
            raise ValueError("Different adaptive search")
        plan = sealed_write(
            root / "assessment-plan.json",
            {
                "protocol": "adaptive-revision-assessment-1",
                "search": manifest["artifact_sha256"],
                "code": identity(),
                "omitted": omitted,
                "grid": list(runner.adaptive.replay_grid(runner.STEPS[-1])),
            },
        )
        digest = plan["artifact_sha256"]
        if (root / "frozen.json").exists() and any(
            not (root / "fits" / f"{k}.json").is_file() for k in jobs
        ):
            raise ValueError("Missing sealed fit")
        queue = [(root, digest, manifest, k, v) for k, v in jobs.items()]
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(pool.map(_job, queue))
        if plan["code"] != identity():
            raise ValueError("Changed assessment sources")
        frozen = sealed_write(root / "frozen.json", {"plan": digest, "fits": fits})
        print(
            "All training choices frozen. Replaying omitted training events.",
            flush=True,
        )
        inputs = {k: v[0] for k, v in jobs.items()}
        return review.prior._assess(
            root, plan, inputs, tasks, dict.fromkeys(inputs), frozen
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=runner.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
