"""Gate deterministic peak feedback on actual replays of constrained refits."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import feature_feedback
from autoformalism.research.recovery_peak_timing import TOLERANCE_MIN
from autoformalism.staged_topology import content_hash
from scripts import assess_local_peak as review
from scripts import run_feature_refit as pilot
from scripts.run_public_cstr_discovery import checkpoint


def _trial(name, b):
    attempt = b["attempt"]
    return {
        "source": name,
        "timing": b["timing"],
        "settled": attempt["terminal_matches"]
        and attempt["stop"] not in ("budget", "solver_limit", "numerical_failure"),
        "qualified": b["passed"],
        "within_budget": b["regressions"] == [],
        "regressions": b["regressions"],
        "nmse": b.get("nmse"),
    }


def decision(prior, report, weighted, analysis):
    """Treat isolated successes and unresolved starts as reasons to investigate."""
    branches = report["branches"]
    paired = [_trial(f"constrained/{name}", b) for name, b in branches.items()]
    others = [
        _trial(f"weight={weight}/{name}", b)
        for weight, data in weighted.items()
        for name, b in data["branches"].items()
    ]
    key = prior["feedback"]["early_doses"][0]
    timing = prior["branches"][0]["timing"]
    ids = timing["groups"][key]["events"]
    before = max(abs(timing["events"][k]["error_minutes"]) for k in ids)
    costs = [
        t["source"]
        for t in others
        if t["settled"]
        and t["qualified"]
        and t["regressions"]
        and all(
            t["timing"][k] is not None and abs(t["timing"][k]) < before for k in ids
        )
    ]
    status = "inconclusive"
    if report["supported"]:
        status = "repaired"
    elif (
        costs
        and report["paired_stop"]
        and len(paired) == 2
        and analysis.get("rank", 0) > 0
        and not analysis["unreliable"]
        and not any(
            b["corrected"]
            for data in weighted.values()
            for b in data["branches"].values()
        )
        and all(
            t["settled"]
            and t["qualified"]
            and t["within_budget"]
            and all(
                t["timing"][k] is not None and t["timing"][k] < -TOLERANCE_MIN
                for k in ids
            )
            for t in paired
        )
    ):
        status = "tradeoff"
    return {
        "status": status,
        "trials": paired + others,
        "timing_gains_with_regressions": costs,
    }


def _assess(inputs, prior, results, weighted):
    e = pilot.pilot.source.runner.search.prepare(
        *inputs, pilot.pilot.source.runner.search.SETTINGS["seed"]
    ).engine
    e.set_resolution(prior["fit"]["rk4_substeps"])
    shots = {}
    for start in pilot.STARTS:
        shot = results[start]
        terminal = None
        if shot["terminal"] is not None:
            terminal = {"parameters": shot["terminal"]}
            e.replay(terminal)
        shots[start] = shot | {
            "terminal": terminal,
            "stop": shot["stop"] if shot["success"] else "solver_limit",
        }
    replay = review._review(inputs, prior, shots)
    screen = results["sensitivity"]
    evidence = decision(prior, replay, weighted, screen)
    return {
        "sensitivity": screen,
        "replay": replay,
        "evidence": evidence,
        "feedback": feature_feedback.feedback(inputs, prior, evidence),
    }


def _job(args):
    root, plan, name, case, weighted = args
    shots = {
        stage: pilot.receipt(root, plan["search"], f"{name}-{stage}")
        for stage in pilot.STAGES
    }
    record = checkpoint(
        root / "review",
        name,
        content_hash([plan, name]),
        partial(_assess, *case, shots, weighted),
    )
    return name, record


def run(root: Path, workers: int):
    search = pilot.run(root, workers)
    with _lock(root):
        cases = pilot.pilot.intake()
        source = sealed_read(pilot.pilot.ROOT / "summary.json")
        if source["artifact_sha256"] != pilot.SUMMARY:
            raise ValueError("Different weighted review")
        plan = sealed_write(
            root / "review-plan.json",
            {
                "search": search,
                "source": pilot.SUMMARY,
                "code": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (
                        Path(__file__),
                        Path(feature_feedback.__file__),
                        Path(review.__file__),
                    )
                },
            },
        )
        tasks = [
            (
                root,
                plan,
                k,
                case,
                {str(w): source["results"][f"{k}-{w}"] for w in pilot.pilot.WEIGHTS},
            )
            for k, case in cases.items()
        ]
        with ProcessPoolExecutor(workers) as pool:
            results = dict(pool.map(_job, tasks))
        return sealed_write(
            root / "summary.json", {"plan": plan["artifact_sha256"], "results": results}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    summary = run(args.root, args.workers)
    for key, result in summary["results"].items():
        print(key, result["evidence"]["status"], result["feedback"]["text"])
    print(summary["artifact_sha256"])
