"""Fit the fixed reference equations from scratch, before any validation access."""

from __future__ import annotations

import argparse
import hashlib
import platform
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.trajectory_function_fitting import _rows, fit_formula
from autoformalism.research.trajectory_nonnegative_fitting import fit_nonnegative
from autoformalism.staged_topology import content_hash
from scripts import reference_equations as equations
from scripts.trajectory_function_intake import PUBLIC

ROOT = Path("output/reference-refits-20261211")
BUDGET = {"seed": 100, "starts": 2, "max_evaluations": 1000, "wall_seconds": 600.0}
ARMS = {"constrained": fit_nonnegative, "least_squares": fit_formula}
# Post-initial, all-public-training variance, equal targets and equal events.
# These numbers only enter reporting. Workers receive no validation scores.
REFERENCES = {
    "t2-fixed": 0.015611979928775343,
    "t2-modulated": 0.01566722058830868,
    "cstr-easy": 2.84269057e-8,
    "cstr-scalar": 0.0022132255,
    "cstr-memory": 0.0019104489,
    "basin": 2.80750061e-5,
}


def events(task: str, split: str) -> list[dict]:
    """Check the public seal and adapt the two public channel-group names."""
    if split not in {"train", "val"} or task not in equations.TASKS.values():
        raise ValueError("Unknown task or split")
    packet = read_seal(PUBLIC / task / f"{split}.json")
    if packet["name"] != split:
        raise ValueError("Unexpected split")
    rows = packet["rows"]
    for row in rows:
        row["inputs"] = row.pop("external_inputs")
        row["covariates"] = row.pop("fixed_covariates")
    _rows(rows, split)
    return rows


def training_plan() -> tuple[dict, dict]:
    """Derive the same training inputs on every run and bind the numerical policy."""
    rows = {
        task: events(task, "train") for task in sorted(set(equations.TASKS.values()))
    }
    models = {k: equations.build(k, rows[t]) for k, t in equations.TASKS.items()}
    files = [Path(__file__), Path(equations.__file__)]
    files.extend(
        Path(mod.__file__)
        for mod in (
            equations.meal,
            equations.insulin,
            equations.insulin.basal,
            equations.detention,
            equations.detention.family,
            equations.detention.folds,
        )
    )
    return {
        "protocol": "supplied-equation-refits-1",
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "package_sha256": _source_identity(),
        "runtime": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("casadi", "scipy", "numpy")},
        },
        "tasks": equations.TASKS,
        "models": models,
        "training": {k: content_hash(r) for k, r in rows.items()},
        "budget": BUDGET,
        "arms": list(ARMS),
        "scoring": {
            "metric": "post-initial mean NMSE",
            "relative_allowance": 0.10,
            "diagnostic_references": REFERENCES,
            "select_on_validation": False,
        },
    }, rows


def _fit(args: tuple) -> str:
    path, key, model, arm, spec, rows, budget = args
    if not path.exists():
        result = ARMS[arm](spec["graph"], spec["formula"], rows, **budget)
        if result.pop("seconds") >= budget["wall_seconds"]:
            raise RuntimeError(f"Wall guard interrupted {model}/{arm}")
        sealed_write(path, {"identity": key, "fit": result})
    return f"{model} / {arm}"


def _jobs(root: Path, plan: dict, rows: dict) -> list[tuple]:
    return [
        (
            root / "fits" / f"{model}-{arm}.json",
            content_hash([plan["artifact_sha256"], model, arm]),
            model,
            arm,
            spec,
            rows[plan["tasks"][model]],
            plan["budget"],
        )
        for model, spec in plan["models"].items()
        for arm in plan["arms"]
    ]


def _verify(root: Path, plan: dict, rows: dict) -> dict:
    records = {}
    for path, key, model, arm, spec, _, budget in _jobs(root, plan, rows):
        record = sealed_read(path)
        fit = record["fit"]
        if (
            record["identity"] != key
            or fit["budget"] != budget
            or fit["evaluations"] > budget["max_evaluations"]
            or fit["starts_attempted"] != budget["starts"]
            or fit["graph_sha256"] != content_hash(spec["graph"])
            or fit["formula_sha256"] != content_hash(spec["formula"])
            or fit["runtime_versions"] != plan["runtime"]
        ):
            raise ValueError(f"Fit does not match plan for {model}/{arm}")
        records[path.name] = record["artifact_sha256"]
    return {"plan": plan["artifact_sha256"], "fits": records}


def frozen_inputs(root: Path) -> tuple[dict, dict, dict]:
    """Require the entire fixed roster and current training receipts before scoring."""
    frozen = sealed_read(root / "frozen.json")
    expected, rows = training_plan()
    plan = sealed_read(root / "plan.json")
    if plan["artifact_sha256"] != content_hash(expected) or (
        frozen["artifact_sha256"] != content_hash(_verify(root, plan, rows))
    ):
        raise ValueError("Frozen experiment has changed")
    return frozen, plan, rows


def run(root: Path, workers: int = 1) -> dict:
    """Resume at completed model/arm boundaries and seal every result, failures too."""
    with _lock(root):
        plan, rows = training_plan()
        plan = sealed_write(root / "plan.json", plan)
        jobs = _jobs(root, plan, rows)
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for name in pool.map(_fit, jobs):
                    print(name, flush=True)
        else:
            for job in jobs:
                print(_fit(job), flush=True)
        return sealed_write(root / "frozen.json", _verify(root, plan, rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    args = parser.parse_args()
    print("Frozen", run(args.root, args.workers)["artifact_sha256"])
