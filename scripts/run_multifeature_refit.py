"""Compare original and automatically revised T2 graphs on the same fitting rows."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import multifeature_refit as joint
from autoformalism.staged_topology import content_hash
from scripts import probe_feature_candidate as catalog
from scripts import probe_local_peak as original
from scripts import recover_feature_refit as recovery
from scripts import run_feature_refit as pilot
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-multifeature-20261214")
EDITED = "b082700439829eca0c78e9863f12d4ac126b65ee8bc0f6f42a5a12d6a59e9334"
MODES = ("shape", "timed")
LIMIT = 150


def intake():
    """Use sealed graph choices and the preceding trial's two initializations."""
    prior = sealed_read(recovery.ROOT / "summary.json")
    before = sealed_read(catalog.ROOT / "summary.json")
    weighted = sealed_read(original.ROOT / "search.json")
    if (
        prior["artifact_sha256"] != catalog.SOURCE
        or before["artifact_sha256"] != EDITED
        or weighted["artifact_sha256"] != pilot.SEARCH
    ):
        raise ValueError("Changed source results")
    cases = {}
    for key, case in original.intake().items():
        edit = catalog.child(case, prior["results"][key]["feedback"])
        if (edit is not None) != (key in before["results"]):
            raise ValueError("Inconsistent revision roster")
        slow = pilot.receipt(original.ROOT, weighted, f"{key}-slower-0.1")["parameters"]
        for role, parent in (("parent", case), ("edited", edit)):
            if parent is None:
                continue
            if role == "edited":
                spec = parent[0][1]["spec"]
                if (
                    spec["formula"]["equations"]["I"]
                    != before["results"][key]["equation"]
                ):
                    raise ValueError("Different edited equation")
            initial = parent[1]["fit"]["parameters"]
            second = slow if role == "parent" else slow | {catalog.GAIN: 0.0}
            if initial.keys() != second.keys() or initial == second:
                raise ValueError("Expected two distinct starts")
            cases[f"{key}-{role}"] = (parent, {"retained": initial, "slower": second})
    return cases


def problem(case, mode: str):
    if mode not in MODES:
        raise ValueError("Unknown fitting mode")
    inputs, prior = case
    if prior["fit_ids"] != [r["trajectory_id"] for r in inputs[2]]:
        raise ValueError("Different fitting rows")
    search = original.source.runner.search
    obj = search.prepare(*inputs, search.SETTINGS["seed"])
    obj.engine.set_resolution(prior["fit"]["rk4_substeps"])
    model = joint.JointSearch(obj, prior["fit"]["parameters"], timed=mode == "timed")
    recovery._roundoff(model)
    return model


def _stage(model, parameters: dict) -> dict:
    """Keep an unsuccessful stop distinct from a usable intermediate fit."""
    shot = model.solve(parameters, limit=LIMIT)
    if shot["parameters"] is not None:
        shot = recovery._terminal(model, shot)
    if shot["terminal"] is not None:
        z = model.encode(model.e.vector(shot["terminal"]))
        try:
            values = model.evaluate(z)[2][:, 0]
            shot["end_min_slack"] = float(values[1:].min())
        except ArithmeticError:
            shot["end_min_slack"] = None
    return shot


def _trial(root, digest, label, case, mode, initial):
    model = problem(case, mode)
    # Only the smooth prediction/feature columns enter this scaling.
    screen = checkpoint(
        root / "screen", label, content_hash([digest, label, "screen"]), model.screen
    )
    factors = recovery.rescale(model, screen)
    first = checkpoint(
        root / "first",
        label,
        content_hash([digest, label, screen]),
        partial(_stage, model, initial),
    )
    shots = [first]
    if not first["success"] or first["parameters"] != first["terminal"]:
        start = first["terminal"] or first["parameters"]
        if start is not None and first.get("end_min_slack") is not None:
            shots.append(_stage(model, start))
    last = shots[-1]
    feasible = [s for s in shots if s["parameters"] is not None]
    if feasible:
        best = min(feasible, key=lambda s: s["feature_mse"])
        if (
            last["feature_mse"] is None
            or best["feature_mse"] + 1e-8 < last["feature_mse"]
        ):
            last = last | {
                "parameters": best["parameters"],
                "feature_mse": best["feature_mse"],
            }
    return last | {
        "stages": len(shots),
        "units": factors,
        "screen": content_hash(screen),
        "calls": sum(s["calls"] for s in shots),
        "jacobians": sum(s["jacobians"] for s in shots),
    }


def _job(args):
    root, digest, label, *details = args
    if (root / "search.json").exists() and not (
        root / "runs" / f"{label}.json"
    ).is_file():
        raise ValueError("Missing sealed trial")
    row = checkpoint(
        root / "runs",
        label,
        content_hash([digest, label]),
        partial(_trial, root, digest, label, *details),
    )
    print(label, row["stages"], row["stop"], row["feature_mse"], flush=True)
    return label, content_hash(row)


def identity():
    files = (
        Path(__file__),
        Path(joint.__file__),
        Path(recovery.__file__),
        Path(catalog.__file__),
        Path(joint.peaks.__file__),
    )
    return pilot.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }


def run(root: Path, workers: int):
    if not 1 <= workers <= 8:
        raise ValueError("Expected one to eight workers")
    with _lock(root):
        cases = intake()
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "multi-feature-1",
                "parents": catalog.SOURCE,
                "edited": EDITED,
                "cases": {key: content_hash(value) for key, value in cases.items()},
                "weighted": pilot.SEARCH,
                "code": identity(),
                "modes": list(MODES),
                "policy": joint.POLICY,
                "limit_per_stage": LIMIT,
                "max_stages": 2,
            },
        )
        tasks = [
            (root, plan["artifact_sha256"], f"{key}-{mode}-{start}", case, mode, params)
            for mode in MODES
            for key, (case, starts) in cases.items()
            for start, params in starts.items()
        ]
        with ProcessPoolExecutor(workers) as pool:
            runs = dict(pool.map(_job, tasks))
        if plan["code"] != identity():
            raise ValueError("Changed search code")
        return sealed_write(
            root / "search.json", {"plan": plan["artifact_sha256"], "runs": runs}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
