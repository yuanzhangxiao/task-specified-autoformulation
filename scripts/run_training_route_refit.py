"""Freeze fixed parent graphs, then compare ordinary and contrast-protected fits."""

from __future__ import annotations

import argparse
import hashlib
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import (
    discovery_checks,
    feature_refit,
    fitting_input_support,
    revision_search,
    staged_fit_search,
    trajectory_function_fitting,
)
from autoformalism.research import (
    training_route_refit as fit,
)
from autoformalism.staged_topology import content_hash
from scripts import run_public_cstr_discovery as cache
from scripts import run_role_constraints as upstream

ROOT = Path("output/orion-training-route-refit-20261214")
AUDIT = Path("output/hybrid-public-reading-20261213/training-route-audit.json")
SOURCE = "0e4b1fb2f261134333a1cd4f22e2d8652b4cb7d9dba7b04fef0fa7dd03904a7a"


def intake() -> tuple:
    """Verify all archived candidates and reopen only their training split."""
    audit = sealed_read(AUDIT)
    plan = sealed_read(upstream.ROOT / "plan.json")
    if audit["artifact_sha256"] != SOURCE or audit["plan"] != plan["artifact_sha256"]:
        raise ValueError("Unexpected training handoff")
    task = audit["model"].rsplit("-", 1)[0]
    settings = plan["settings"]
    inputs = settings["inputs"][task]
    release = upstream.run.base.PUBLIC / settings["releases"][task]
    rows = upstream.run.base.events(release, "train")
    if content_hash(rows) != inputs["training"]:
        raise ValueError("Changed fitting rows")
    parents = {}
    for row in audit["training_results"]:
        key = task + "-" + row["model"]
        spec = plan["jobs"][key]["spec"]
        receipt = sealed_read(upstream.ROOT / "fits" / (key + ".json"))
        result = receipt["result"]
        saved = result["fit"]
        if (
            receipt["upstream"] != content_hash([audit["plan"], key])
            or result["initial"]["reasons"]
            or not result["audit"]["reasons"]
            or saved["graph_sha256"] != content_hash(spec["graph"])
            or saved["formula_sha256"] != content_hash(spec["formula"])
            or saved["parameters"].keys() != spec["formula"]["parameters"].keys()
            or saved["substeps"] != 2
            or key in parents
        ):
            raise ValueError("Changed, repeated or unqualified parent")
        parents[key] = (
            spec | {"formula": spec["formula"] | {"parameters": saved["parameters"]}},
            result["audit"],
        )
    if len(parents) != 12:
        raise ValueError("Incomplete handoff")
    return inputs["contract"], rows, parents


def code() -> dict:
    files = [
        Path(m.__file__)
        for m in (
            cache,
            fit,
            feature_refit,
            revision_search,
            staged_fit_search,
            fitting_input_support,
            trajectory_function_fitting,
            fit.common,
            fit.edits,
            discovery_checks,
        )
    ]
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), *files]
    }


def _job(args):
    root, pin, name, contract, spec, rows = args
    model, starts, focus = fit.prepare(contract, spec, rows)
    results = {}
    for arm in fit.ARMS:
        results[arm] = {}
        for label, x in starts.items():
            key = f"{name}-{arm}-{label}"
            shot = cache.checkpoint(
                root / "attempts",
                key,
                content_hash([pin, key, x]),
                partial(model.run, x, arm),
            )
            results[arm][label] = shot
            print(
                name.split("-")[-1], arm, label, shot["calls"], shot["stop"], flush=True
            )
    return name, {"focus": focus, "starts": starts, "trials": results}


def run(root: Path, workers: int) -> dict:
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1 to 8 workers")
    with _lock(root):
        contract, rows, parents = intake()
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "training-route-refit-1",
                "audit": SOURCE,
                "training": content_hash(rows),
                "contract": content_hash(contract),
                "models": {k: content_hash(v) for k, v in parents.items()},
                "budget_per_start": fit.LIMIT,
                "runtime": {
                    "python": platform.python_version(),
                    **{k: version(k) for k in ("numpy", "scipy", "casadi")},
                },
                "code": code(),
            },
        )
        pin = plan["artifact_sha256"]
        tasks = [
            (root, pin, name, contract, spec, rows)
            for name, (spec, _) in parents.items()
        ]
        with ProcessPoolExecutor(workers) as pool:
            records = dict(pool.map(_job, tasks))
        if code() != plan["code"]:
            raise ValueError("Source changed during fit")
        return sealed_write(root / "fits.json", {"plan": pin, "records": records})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
