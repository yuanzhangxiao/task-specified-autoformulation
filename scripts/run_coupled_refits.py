"""Compare automatically nominated parameter blocks within each training lock."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import (
    coupled_blocks,
    coupled_metrics,
    feedback_advice,
    feedback_windows,
    fitting_input_support,
)
from autoformalism.staged_topology import content_hash
from scripts import check_coupled_refits as audit
from scripts import check_feedback_probes as review
from scripts import coupled_refit as solver
from scripts import load_coupled_fit, load_feedback_fit, run_feedback_probes
from scripts.run_public_cstr_discovery import checkpoint


def _implementation() -> str:
    """Include upstream engine, solver, block and selector logic in the pin."""
    return content_hash(
        [
            run_feedback_probes._implementation(),
            _runtime(),
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            *[
                hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                for m in (
                    solver,
                    feedback_advice,
                    load_coupled_fit,
                    review,
                    audit.compensating_paths,
                )
            ],
        ]
    )


def _verify(folder: Path, packet: dict, row: dict) -> tuple[dict, dict]:
    """Rebuild the frozen comparison and its recommendation on this fold alone."""
    decision = sealed_read(folder / "feedback.json")
    assessment = sealed_read(folder / "assessment.json")
    evidence = feedback_windows.assess(
        packet["report"],
        packet["curves"],
        packet["fit"]["scales"],
        train=packet["train"],
    )
    if (
        decision["artifact_sha256"] != row["receipt"]
        or packet["status"] != "ready"
        or any(d["choice"] != packet["choice_sha256"] for d in (assessment, decision))
        or decision["assessment"] != assessment["artifact_sha256"]
        or decision["evidence"] != content_hash(evidence)
        or decision["advice"] != feedback_advice.compose(evidence, assessment["study"])
        or decision["advice"]["action"] != row["feedback_action"]
    ):
        raise ValueError("Unverified feedback or training fold")
    return evidence, decision["advice"]


def _solve(job):
    folder, pin, packet, original, evidence, goal, arm, keys, start, budget = job
    key = content_hash([pin, goal, arm, keys, start, budget])
    return checkpoint(
        folder,
        f"{goal}-{arm}-{start}",
        key,
        lambda: solver.optimize(
            solver.BlockSearch(packet, original, evidence, keys, goal, budget), start
        ),
    )


def _arms(selection: dict, expanded: bool):
    """Skip duplicate coordinate sets and keep the expanded window fixed."""
    for goal in solver.GOALS:
        seen = set()
        for arm, keys in selection["blocks"].items():
            if goal == "window" and (expanded or arm == "receiver"):
                continue
            if tuple(keys) in seen:
                continue
            seen.add(tuple(keys))
            yield goal, arm, keys


def _contrasts(trials: list[dict], resolution: float) -> list[dict]:
    """Bound gains over source alone using both matched starts, within a graph."""
    controls = {r["goal"]: r for r in trials if r["arm"] == "source"}
    comparisons = []
    for row in trials:
        goal = row["goal"]
        if row["arm"] not in {"coupled", "term"}:
            continue
        source = controls[goal]
        window = goal == "window"
        field = "window_rmse" if window else "score"
        margin = resolution if window else solver.EPS
        item = {
            "goal": goal,
            "arm": row["arm"],
            "metric": "window_rmse" if window else "unexposed_nmse",
            "threshold": margin,
            "threshold_basis": "channel_resolution"
            if window
            else "numerical_roundoff_only",
        }
        if not source["agreement"] or not row["agreement"]:
            comparisons.append(item | {"status": "unresolved"})
            continue
        a = [r[field] for r in source["attempts"]]
        b = [r[field] for r in row["attempts"]]
        gain = [min(a) - max(b), max(a) - min(b)]
        status = (
            "lower"
            if gain[0] > margin
            else "higher"
            if gain[1] < -margin
            else "no_clear_separation"
        )
        comparisons.append(item | {"status": status, "reduction_range": gain})
    return comparisons


def _comparison(
    folder, implementation, original, packet, evidence, advice, budget, pool
):
    e = solver.refit_feedback.engine_for(packet)
    free = [k for k, f in zip(e.keys, e.free, strict=True) if f]
    selection = coupled_blocks.select(packet["spec"], packet["fit"], free, advice)
    if selection["status"] != "selected":
        return selection
    entry = review.matched(evidence, evidence["selection"])
    pair = entry["pair"]
    resolution = entry["channels"][selection["source"]]["resolution"]
    support = fitting_input_support._coverage(
        {row.trajectory_id: row.inputs[pair["driver"]] for row in e.rows}
    )
    if support["rare_ids"] != [pair["on"]]:
        return {
            "status": "withheld",
            "reason": "No unique exposed event",
            "selection": selection,
        }
    stats = coupled_metrics.assess(packet["train"], packet["curves"], e.scales, pair)
    pin = content_hash(
        [implementation, original, packet, evidence, advice, selection, budget]
    )
    plan = {
        "pin": pin,
        "selection": selection,
        "budget": budget,
        "focus": evidence["selection"],
        "training_only": True,
    }
    sealed_write(folder / "plan.json", plan)
    arms = list(_arms(selection, "expanded_sha256" in packet))
    jobs = [
        (folder, pin, packet, original, evidence, goal, arm, keys, start, budget)
        for goal, arm, keys in arms
        for start in (0, 1)
    ]
    shots = list(pool.map(_solve, jobs))
    print(folder, len(shots), "searches, checking replays", flush=True)
    checks = [
        (
            folder,
            pin,
            packet,
            original,
            evidence,
            goal,
            arm,
            keys,
            budget,
            shots[2 * i : 2 * i + 2],
        )
        for i, (goal, arm, keys) in enumerate(arms)
    ]
    trials = list(pool.map(audit.inspect, checks))
    return plan | {
        "status": "checked",
        "baseline": stats,
        "window_rmse": solver.anchors(
            e, evidence, original["curves"], packet["curves"]
        )[0].compare(packet["curves"])["window_rmse"],
        "comparisons": trials,
        "versus_source": _contrasts(trials, resolution),
    }


def run(args) -> dict:
    """Authenticate the entire roster and isolate training complements."""
    coverage = sealed_read(args.feedback / "coverage.json")
    rows = coverage["rows"]
    if (
        not coverage["training_only"]
        or coverage["changes_decisions"]
        or sorted(r["label"] for r in rows) != load_feedback_fit.labels(args.source)
        or args.budget < 2
        or args.workers < 1
    ):
        raise ValueError("Invalid rehearsal coverage or resources")
    implementation = _implementation()
    plan = {
        "training_only": True,
        "changes_decisions": False,
        "coverage": coverage["artifact_sha256"],
        "expanded": args.expanded is not None,
        "budget": args.budget,
        "implementation": implementation,
        "audit": hashlib.sha256(Path(audit.__file__).read_bytes()).hexdigest(),
    }
    results = {}
    with _lock(args.out), ProcessPoolExecutor(max_workers=args.workers) as pool:
        sealed_write(args.out / "plan.json", plan)
        for row in rows:
            label = row["label"]
            if row["status"] != "ready":
                results[label] = {"status": "withheld", "reason": row["status"]}
                continue
            print(label, "restoring", flush=True)
            original = load_feedback_fit.load(args.source, label, joint=args.joint)
            if row["choice_sha256"] != original["choice_sha256"]:
                raise ValueError("Changed locked choice")
            evidence, advice = _verify(args.feedback / label, original, row)
            result = results[label] = {
                "choice": row["choice_sha256"],
                "receipt": row["receipt"],
            }
            for variant in ("original", "expanded") if args.expanded else ("original",):
                packet = (
                    original
                    if variant == "original"
                    else load_coupled_fit.expanded(original, args.expanded)
                )
                folder = args.out / label / variant
                print(folder, "selecting and refitting", flush=True)
                with _lock(folder):
                    result[variant] = _comparison(
                        folder,
                        implementation,
                        original,
                        packet,
                        evidence,
                        advice,
                        args.budget,
                        pool,
                    )
                if result[variant]["status"] == "withheld":
                    break
        if _implementation() != implementation:
            raise ValueError("Fitting implementation changed during rehearsal")
        return sealed_write(args.out / "summary.json", plan | {"results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "feedback", "out", "joint", "expanded"):
        parser.add_argument(
            "--" + name, type=Path, required=name not in ("joint", "expanded")
        )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--budget", type=int, default=solver.BUDGET)
    print(run(parser.parse_args())["artifact_sha256"])


if __name__ == "__main__":
    main()
