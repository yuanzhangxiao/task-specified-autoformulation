"""Polish a near-feasible terminal iterate when the best feasible fit is unsettled."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_response_memory as fit
from scripts.run_public_cstr_discovery import checkpoint


def _polish(case, driver, minutes, mode, terminal):
    model = fit.problem(case, driver, minutes)
    model.gap = mode == "gap"
    # Put the new rate on the same log scale at both starts. Recover physical
    # bounds before recentering on the incumbent trial's last iterate.
    z = model.encode(model.e.vector(terminal))
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite terminal")
    for power in range(17):
        w = np.clip(z / 2**power, model.lo, model.hi)
        try:
            if model.evaluate(w)[2][1:, 0].min() >= -0.02:
                break
        except ArithmeticError:
            continue
    else:
        return {"status": "no_nearby_start"}
    base = model.decode(w)
    lower, upper = model.decode(model.lo), model.decode(model.hi)
    model.origin = base.copy()
    model.units = np.maximum(abs(base), np.maximum(model.e.units, 0.1))[model.active]
    if driver != fit.CONTROL:
        model.units[model.names.index(fit.memory.RATE)] = 1.0
    model.lo, model.hi = model.encode(lower), model.encode(upper)
    screen = model.screen()
    if screen["unreliable"] or not screen.get("columns"):
        return {"status": "unresolved_sensitivity", "screen": screen}
    if driver != fit.CONTROL:
        screen["columns"].pop(fit.memory.RATE, None)
    fit.pilot.recovery.rescale(model, screen)
    start = dict(zip(model.e.keys, base.tolist(), strict=True))
    result = fit.pilot._stage(model, start)
    return {"status": "attempted", "start": start, "halvings": power, "result": result}


def select(old: dict, repair: dict) -> dict:
    """An unresolved continuation cannot displace a better saved point."""
    new = repair.get("result")
    if not new or not new["parameters"]:
        return old
    if old["parameters"] is not None and old["feature_mse"] + 1e-8 < new["feature_mse"]:
        return old
    return new


def _job(args):
    root, identity, case, driver, minutes, label, task = args
    results = {}
    for mode, trial in task["trials"].items():
        if trial["terminal"] is None or (
            trial["success"] and trial["parameters"] == trial["terminal"]
        ):
            continue
        repair = checkpoint(
            root / "attempts",
            f"{label}-{mode}",
            content_hash([identity, label, mode, task]),
            partial(_polish, case, driver, minutes, mode, trial["terminal"]),
        )
        results[mode] = select(trial, repair)
        print(label, mode, repair["status"], results[mode]["stop"], flush=True)
    return label, task | {"trials": task["trials"] | results}


def run(root: Path, workers: int, *, ready: bool = False):
    """Allow early recovery from sealed, complete start pairs of objectives."""
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1 to 8 workers")
    full = None if ready else fit.run(root, workers)
    directory = root / "polish"
    with _lock(directory):
        plan = sealed_read(root / "plan.json")
        cases = fit.intake()
        if (
            plan["source"] != fit.SOURCE
            or plan["code"] != fit.identity()
            or plan["cases"]
            != {f"{n}-{s}": content_hash(v) for (n, s), v in cases.items()}
        ):
            raise ValueError("Changed campaign")
        pin = sealed_write(
            directory / "plan.json",
            {
                "search": plan["artifact_sha256"],
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        tasks = []
        for (name, driver), (case, _) in cases.items():
            for key, minutes in fit.STARTS.items():
                label = f"{name}-{driver}-{key}"
                path = root / "runs" / f"{label}.json"
                if ready and not path.exists():
                    continue
                saved = sealed_read(path)
                if saved["upstream"] != content_hash(
                    [plan["artifact_sha256"], label]
                ) or (full and full["runs"][label] != saved["result"]):
                    raise ValueError("Changed start")
                tasks.append(
                    (
                        directory,
                        pin["artifact_sha256"],
                        case,
                        driver,
                        minutes,
                        label,
                        saved["result"],
                    )
                )
        with ProcessPoolExecutor(workers) as pool:
            results = dict(pool.map(_job, tasks))
        if ready:
            return {"processed": len(results)}
        return sealed_write(
            directory / "results.json",
            {
                "plan": pin["artifact_sha256"],
                "initial": full["artifact_sha256"],
                "runs": results,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=fit.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers, ready=True))
