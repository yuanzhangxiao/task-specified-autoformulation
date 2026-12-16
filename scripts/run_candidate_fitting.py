"""Checkpoint a fixed prefix of the fresh public constructor's training candidates."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import structural_error
from autoformalism.research.candidate_fitting import PROTOCOL, fit_candidate
from autoformalism.staged_topology import content_hash
from scripts import fitting_intake, run_automatic_construction
from scripts.run_public_cstr_discovery import checkpoint


def _identity() -> dict:
    return {
        "protocol": PROTOCOL,
        "structural_error_protocol": structural_error.PROTOCOL,
        "runtime": _runtime(),
        "src": _source_identity(),
        "scripts": [
            content_hash(Path(p).read_text())
            for p in (
                __file__,
                fitting_intake.__file__,
                run_automatic_construction.__file__,
            )
        ],
    }


def structural_summary(result: dict) -> dict:
    """Surface advisory evidence independently of the optimizer decision."""
    report = result["feedback"]["structural_error"]
    return {
        name: report[name]
        for name in (
            "status",
            "action",
            "training_nmse_lower_bound",
            "mean_excluded",
            "pointwise_excluded",
        )
    }


def _run(args: tuple) -> dict:
    root, task, key, packet, settings, i = args
    candidate = packet["candidates"][i]
    name = f"{task}-{i:02}"
    print(f"Fitting or verifying {name}", flush=True)
    result = checkpoint(
        root,
        name,
        content_hash([key, task, i, candidate]),
        partial(
            fit_candidate,
            packet["contract"],
            candidate,
            packet["train"],
            **settings,
        ),
    )
    return {
        "id": name,
        "family": candidate.get("family"),
        "decision": result["decision"]["action"],
        "structural_error": structural_summary(result),
        "decay_blocks": result["decay_blocks"],
        "shared_decay": result["feedback"].get("shared_decay", {}).get("action"),
        "nmse": result.get("nmse"),
        "per_target": result.get("per_target"),
        "selected": result.get("selected"),
        "search_calls": result["search_calls"],
        "information": (result["information"] or {}).get("status"),
        "sensitivity_calls": (result["information"] or {}).get("calls", 0),
        "candidate_sha256": content_hash(candidate),
    }


def run(
    root: Path,
    tasks: list[str],
    *,
    limit: int = 2,
    workers: int = 1,
    seed: int = 100,
    calls_per_start: int = 1500,
) -> dict:
    """Bind code, public input, candidate order and budget before optimization."""
    if (
        not tasks
        or len(set(tasks)) != len(tasks)
        or not set(tasks) <= fitting_intake.TASKS.keys()
    ):
        raise ValueError("Require distinct known tasks")
    if workers < 1 or seed < 0 or calls_per_start < 6 or limit < 1:
        raise ValueError("Invalid campaign settings")
    with _lock(root):
        settings = {"seed": seed, "calls_per_start": calls_per_start}
        inputs = {t: fitting_intake.prepare(t, limit) for t in tasks}
        plan = sealed_write(
            root / "plan.json",
            _identity()
            | {
                "tasks": tasks,
                "settings": settings,
                "intake": {t: content_hash(v) for t, v in inputs.items()},
            },
        )
        key = plan["artifact_sha256"]
        jobs = []
        for task, packet in inputs.items():
            sealed_write(root / f"{task}-input.json", packet)
            jobs.extend(
                (root, task, key, packet, settings, i)
                for i in range(len(packet["candidates"]))
            )
        if workers == 1:
            rows = list(map(_run, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(_run, jobs))
        if any(plan[k] != v for k, v in _identity().items()):
            raise ValueError("Source changed during fitting")
        return sealed_write(
            root / "summary.json", {"plan": key, "rows": rows, "training_only": True}
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(fitting_intake.TASKS),
        default=list(fitting_intake.TASKS),
    )
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--calls-per-start", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=100)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
