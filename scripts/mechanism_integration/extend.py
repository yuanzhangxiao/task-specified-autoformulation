"""Lock potential continuations of *every* incumbent for an allocation audit only.

The primary pipeline and its old selections are read-only. This module never
reads development requests, evaluation outcomes or extra measurements.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.model_discovery import forecast, inputs, pipeline, protect
from scripts.verification_feedback import priority, revise

from . import pools, prepare

PLAN = ids.PROJECT / "docs/PHASE_C_REVISION_ALLOCATION.md"
CHARGE = priority.WAVES * priority.WIDTH * 2


def runtime() -> dict:
    return {
        "sources": pipeline.sources(),
        "audit": ids.sha(Path(__file__)),
        "protocol": ids.sha(PLAN),
        "workers": ids.sha(Path(pools.__file__)),
    }


def contrast(initial: dict, previous: dict, decision: dict, end: str) -> bool:
    """Check protection and identity with every overlapping continuation."""
    triggered = revise.disposition(initial) == "construct"
    if (
        previous["method"] != "static"
        or triggered != (previous["action"] == "construct")
        or previous["charged"] != CHARGE * triggered
        or decision["charged"] != CHARGE
        or not decision["changes"]["protected"]
    ):
        raise ValueError("Different eligibility, protection or allowance")
    if triggered and (
        end != previous["last"] or any(previous[k] != v for k, v in decision.items())
    ):
        raise ValueError("Continuation differs from primary experiment")
    return triggered


def work(job: tuple) -> tuple:
    root, key, mode, tag, verify = job
    raw, req = prepare.paths(root / "entry", key, mode)
    source = pools.location(root / "training", mode, key)
    dest = pools.location(root / "allocation", mode, key)
    _, original = forecast.model(raw, source, tag)
    problem = inputs.load(raw, req)
    if original["inputs"] != problem.identity or not original["primary"]:
        raise ValueError("A matched initial fit is required in this panel")
    prior = original["strategies"]["initial"]
    basis = prior["last"]
    record = ids.read(source / "assessment.json", basis)
    initial = record["initial"]
    if (
        record["plan"] != original["plan"]
        or record["pool"] != original["pool"]
        or prior["forecast"] != initial["selection"]
        or prior["charged"] != 0
        or prior["selected"]
        != revise.decision(initial, initial["refined"], {})["selected"]
        or "model" not in initial["fits"][initial["selection"]]["option"]
    ):
        raise ValueError("Expected the same selected signed parent")
    if dest.is_symlink() or (verify and not (dest / "result.json").is_file()):
        raise ValueError("Missing or linked continuation")
    with _lock(dest):
        history, end = revise.construct(
            problem.data, problem.context, initial, dest, basis, "static", verify
        )
        selected, guard = protect.choose(initial, history)
        comparison = locks.plain(revise.decision(initial, selected, history))
        triggered = contrast(
            initial, original["strategies"][pipeline.MAIN], comparison, end
        )
        payload = {
            "packet": key,
            "mode": mode,
            "original": tag,
            "basis": basis,
            "last": end,
            "decision": comparison,
            "triggered": triggered,
            "guard": guard,
            "calls": sum(r["diagnostic"]["calls"] for r in history.values()),
        }
        out = revise.record(dest, "result", payload, verify)
    print(mode, key, "triggered" if triggered else "counterfactual", out, flush=True)
    return mode, key, out


def run(root: Path, pin: str, workers: int = 1, *, verify: bool = False) -> str:
    if workers < 1:
        raise ValueError("Positive worker count required")
    enrollment = ids.read(root / "training/lock.json", pin)
    roster = prepare.roster(root / "entry", enrollment["manifest"])
    cases = enrollment["cases"]
    if (
        enrollment["coordinator"] != ids.sha(Path(pools.__file__))
        or set(cases) != set(prepare.CONDITIONS)
        or any(tasks.keys() != roster.keys() for tasks in cases.values())
        or any(Path(k).name != k or k in {"", ".", ".."} for k in roster)
    ):
        raise ValueError("Different training roster")
    jobs = [
        (root, k, m, items[k], verify)
        for m, items in sorted(cases.items())
        for k in sorted(items)
    ]
    dest = root / "allocation"
    if dest.is_symlink() or (
        dest.exists() and any(p.is_symlink() for p in dest.rglob("*"))
    ):
        raise ValueError("Invalid checkpoint location")
    codes = runtime()
    with _lock(dest):
        plan = locks.pin(dest, {"training": pin}, codes)
        results = {m: {} for m in cases}
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for m, k, tag in executor.map(work, reversed(jobs) if verify else jobs):
                results[m][k] = tag
        if (
            codes != runtime()
            or prepare.roster(root / "entry", enrollment["manifest"]) != roster
        ):
            raise ValueError("Audit changed")
        return revise.record(
            dest, "lock", {"selection": pin, "plan": plan, "cases": results}, verify
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
