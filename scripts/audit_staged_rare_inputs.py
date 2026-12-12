"""Recheck fitted single-event inputs with a larger budget and a model ablation."""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.research.staged_fitting import fit_candidate
from autoformalism.staged_topology import content_hash
from scripts import run_staged_fitting as pilot
from scripts.run_public_cstr_discovery import checkpoint


def remove_driver(contract, spec, fit, row, name):
    """Vary one zero-baseline forcing, keeping measured auxiliary histories fixed."""
    if row["inputs"][name][0] != 0 or not any(row["inputs"][name]):
        return {"status": "no_zero_start_pulse"}
    zero = row | {
        "trajectory_id": row["trajectory_id"] + "_without",
        "inputs": row["inputs"] | {name: [0.0] * len(row["time"])},
    }
    out = checks.replay(spec, fit, [row, zero], "train", contract)
    if out["reasons"]:
        return {"status": "failed_replay", "reasons": out["reasons"]}
    on, off = out["curves"]
    delta = {
        n: np.subtract(on["predicted"][n], off["predicted"][n]).tolist()
        for n in fit["scales"]
    }
    return {
        "status": "conditional_model_response",
        "time": row["time"],
        "delta": delta,
        "grid_gap": out["features"]["grid_gap"],
    }


def _diagnose(contract, item, train, settings, base):
    extended = fit_candidate(contract, item["spec"], train, **settings)
    experiments = {}
    for name, row in base["support"]["inputs"].items():
        if (
            row["constant_baseline"] != 0
            or not row["rare_ids"]
            or not row["reachable_targets"]
        ):
            continue
        event = next(r for r in train if r["trajectory_id"] in row["rare_ids"])
        experiments[name] = {
            stage: {
                policy: remove_driver(contract, item["spec"], arm["fit"], event, name)
                for policy, arm in result["arms"].items()
                if arm["fit"] is not None
            }
            for stage, result in (("primary", base), ("extended", extended))
        }
    return {"extended": extended, "ablation": experiments}


def run(root: Path = pilot.ROOT, folder: Path = pilot.PANELS) -> dict:
    """Repeat admitted candidates with singleton inputs, without held scores."""
    dest = root / "extended"
    with _lock(dest):
        setup, panels, tasks = pilot.inputs(folder)
        plan = sealed_read(root / "plan.json")
        frozen = sealed_read(root / "frozen.json")
        if (
            plan["artifact_sha256"] != content_hash(setup)
            or frozen["plan"] != plan["artifact_sha256"]
        ):
            raise ValueError("Numerical run differs from frozen sources")
        todo = {}
        for _, _, contract, item, train, settings in pilot._jobs(
            root, plan, panels, tasks
        ):
            key = item["id"]
            saved = sealed_read(root / "fits" / f"{key}.json")
            if saved["artifact_sha256"] != frozen["fits"][key]:
                raise ValueError("Primary fit changed")
            result = saved["result"]
            if result["support"]["rare_events"] and result["decision"]["selected"]:
                todo[key] = partial(
                    _diagnose,
                    contract,
                    item,
                    train,
                    settings | {"calls_per_start": 2000},
                    result,
                )
        registration = sealed_write(
            dest / "plan.json",
            {
                "frozen": frozen["artifact_sha256"],
                "selected": sorted(todo),
                "calls_per_start": 2000,
                "launcher": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        with ProcessPoolExecutor(2) as pool:
            jobs = {
                key: pool.submit(
                    checkpoint, dest, key, content_hash([registration, key]), f
                )
                for key, f in todo.items()
            }
            return {
                key: j.result()["extended"]["decision"]["action"]
                for key, j in jobs.items()
            }


if __name__ == "__main__":
    print(run())
