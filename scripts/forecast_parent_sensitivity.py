"""Rebuild both parents leaving one whole training event out each time.

This sensitivity study isolates parent admission. There is no child search.
Use a separate directory to keep the original revision study immutable.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import forecast_acceptance as experiment
from scripts import forecast_references as reference
from scripts import run_joint_rehearsal as study

engine = study.engine


def _construct(folder, task, omit, pin):
    text, train, data = engine._input(task, [omit])
    policy = engine._policy(study.POLICY["parents"], study.POLICY["calls"])
    manifest = sealed_write(
        folder / "plan.json", {"policy": policy, "study": pin, "input": data}
    )
    parsed = engine.prose_reader.incumbent(text, train)
    refusal = {"route": "abstain", "model": None}
    if not parsed:
        return refusal | {"reason": "unsupported interpretation"}
    _, c = parsed
    screen = engine.integrated_specification.assess(c, train)
    if (
        screen["status"] == "conflict"
        or screen["initialization"] not in engine.specification_revision.SHARED
        or any(
            c.get("target_domains", {}).get(k) not in ("positive", "nonnegative")
            for k in c["targets"]
        )
    ):
        return refusal | {"reason": "unsupported or conflicting contract"}
    responses = engine.joint_construction.requests(c, train, screen)
    packet = {"train": train, "contract": c, "responses": responses}
    roster = engine.joint_construction.generate(responses, train, policy["max_parents"])
    roster_key = sealed_write(
        folder / "parents.json",
        {"plan": manifest["artifact_sha256"], "roster": roster, "contract": c},
    )["artifact_sha256"]
    options, attempts = [], []
    for i, spec in enumerate(roster["candidates"]):
        fit, entry = engine._fit(folder, f"p{i:02d}", roster_key, packet, spec, policy)
        checks = entry["admission"]
        route = "original"
        if experiment._eligible(entry):
            checks = experiment.check(responses, spec, train, fit)
            route = "warning"
        attempts.append(
            {
                "entry": entry,
                "remaining": checks,
                "points": fit["decision"].get("persistent", []),
            }
        )
        if not checks:
            rank = tuple(entry[k] for k in policy["selection"])
            options.append((route == "warning", rank, route, spec, fit))
    if not options:
        return refusal | {"reason": "no admissible parent", "attempts": attempts}
    _, rank, route, spec, fit = min(options, key=lambda x: x[:2])
    signals = [experiment.forecast.inputs(x) for x in train]
    model = {
        "id": rank[-1],
        "spec": spec,
        "contract": c,
        "fit": fit["fit"],
        "diagnostic_only": True,
        "layout": {k: sorted(v) for k, v in signals[0].items() if k != "time"},
        "status": "selected",
        "source": roster_key,
    }
    model["artifact_sha256"] = content_hash(model)
    if experiment.forecast.predict(model, signals) != [
        r["predicted"] for r in fit["curves"]
    ]:
        raise ValueError("Parent replay mismatch")
    try:
        baseline = reference.fit(train)
    except ValueError as exc:
        baseline = {"unavailable": str(exc)}
    return {"route": route, "attempts": attempts, "model": model, "reference": baseline}


def _one(job):
    root, task, event, key = job
    # Use a digest for the directory, never an untrusted trajectory identifier.
    folder = root / "runs" / content_hash(event)
    choice = engine.storage.checkpoint(
        folder,
        "choice",
        content_hash([key, event]),
        lambda: _construct(folder, task, event, key),
    )
    print(event, choice["route"], flush=True)
    return event, content_hash(choice)


def _plan(task: str) -> dict:
    _, _, info = engine._input(task, [])
    return {
        "task": task,
        "data": info,
        "code": engine._identity(),
        "protocol": "training-parent-sensitivity-1",
        "revision_rounds": 0,
        "policy": experiment.POLICY,
        "search": study.POLICY,
        "files": [
            content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(experiment.__file__),
                Path(reference.__file__),
            )
        ],
    }


def run(root: Path, task: str, workers: int) -> dict:
    """Fit and seal every parent before issuing any forecasts."""
    with _lock(root):
        plan = sealed_write(root / "plan.json", _plan(task))
        key = plan["artifact_sha256"]
        jobs = [(root, task, n, key) for n in plan["data"]["events"]]
        if workers == 1:
            results = dict(map(_one, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = dict(pool.map(_one, jobs))
        if content_hash(_plan(task)) != key:
            raise ValueError("Stale study")
        return sealed_write(root / "locked.json", {"plan": key, "choices": results})


def choices(root: Path):
    """Check the complete set and code identity before opening evaluation data."""
    lock = sealed_read(root / "locked.json")
    plan = sealed_read(root / "plan.json")
    if (
        lock["plan"] != plan["artifact_sha256"]
        or content_hash(_plan(plan["task"])) != lock["plan"]
        or set(lock["choices"]) != set(plan["data"]["events"])
    ):
        raise ValueError("Stale parent study")
    results = {}
    for event, key in lock["choices"].items():
        folder = root / "runs" / content_hash(event)
        record = sealed_read(folder / "choice.json")
        if content_hash(record["result"]) != key or record["upstream"] != content_hash(
            [lock["plan"], event]
        ):
            raise ValueError("Unbound parent model")
        results[event] = record["result"]
    return plan, lock, results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    args = cli.parse_args()
    print(run(args.root, args.task, args.workers)["artifact_sha256"])
