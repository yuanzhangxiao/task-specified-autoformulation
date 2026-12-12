"""Compare fixed-equation fitting objectives on disjoint whole training events."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.trajectory_function_fitting import _rows
from autoformalism.staged_topology import content_hash
from scripts import fit_rollout_objectives as solver
from scripts import fitting_objective_metrics as metrics
from scripts import reference_equations as equations
from scripts import run_reference_refits as reference
from scripts.run_public_cstr_discovery import checkpoint
from scripts.run_t2_meal_revision_policy import _groups, _hash

ROOT = Path("output/fitting-objective-audit-20261212")
GROUPS = Path("configs/t2_insulin_undershoot_v1.json")
LIMITS = (500, 2000)


def partition(task: str, rows: list[dict]) -> dict[str, list[str]]:
    """Retain the old T2 schedule groups and interleave sorted IDs on other tasks."""
    ids = sorted(r.trajectory_id for r in _rows(rows, "train"))
    if task == equations.T2:
        groups = _groups(json.loads(GROUPS.read_text()))
    else:
        n = 3 if task == equations.BASIN else 4
        groups = {str(i): ids[i::n] for i in range(n)}
    members = sorted(i for group in groups.values() for i in group)
    if not all(groups.values()) or members != ids:
        raise ValueError("Expected a complete partition of training events")
    return groups


def _policies(model: str) -> list[str]:
    arms = list(solver.COMMON)
    if equations.TASKS[model] == equations.T2:
        arms.append("insulin_minimum")
    if model in ("cstr-memory", "cstr-scalar"):
        arms.append("varying_only")
    return arms


def _setup() -> tuple[dict, dict]:
    """Recompute the formula's calibration and initial guesses on each fit set."""
    training = {
        task: reference.events(task, "train")
        for task in sorted(set(equations.TASKS.values()))
    }
    folds = {}
    for name, task in equations.TASKS.items():
        rows = training[task]
        for group, ids in partition(task, rows).items():
            train = [r for r in rows if r["trajectory_id"] not in ids]
            folds[f"{name}-{group}"] = {
                "model": name,
                "task": task,
                "fit_ids": [r["trajectory_id"] for r in train],
                "omitted": ids,
                "spec": equations.build(name, train),
                "policies": _policies(name),
            }
    return {
        "protocol": "training-event-objective-pilot-1",
        "folds": folds,
        "runtime": _runtime(),
        "training": {t: content_hash(rows) for t, rows in training.items()},
        "sources": {
            Path(p).name: _hash(Path(p))
            for p in (
                __file__,
                solver.__file__,
                metrics.__file__,
                GROUPS,
                reference.__file__,
                equations.__file__,
                equations.meal.__file__,
                equations.insulin.__file__,
                equations.insulin.basal.__file__,
                equations.detention.__file__,
                equations.detention.family.__file__,
                equations.detention.folds.__file__,
                "scripts/run_public_cstr_discovery.py",
                "scripts/run_t2_meal_revision_policy.py",
                "scripts/score_reference_refits.py",
                "scripts/t2_meal_forecast_metrics.py",
                "scripts/select_t2_undershoot_gain.py",
                "scripts/validate_t2_insulin_undershoot.py",
                "scripts/run_t2_basal_equilibrium.py",
                "src/autoformalism/benchmarks/audited_release.py",
                "src/autoformalism/expressions/parser.py",
                "src/autoformalism/fitting/casadi_initializer.py",
                "src/autoformalism/fitting/public_fitting.py",
                "src/autoformalism/rebuttal/basin_algebra.py",
                "src/autoformalism/rebuttal/prefit_replay.py",
                "src/autoformalism/research/equilibrium_revision.py",
                "src/autoformalism/research/trajectory_basin_balance.py",
                "src/autoformalism/research/trajectory_function_fitting.py",
                "src/autoformalism/search/requirement_feedback.py",
                "src/autoformalism/search/topology_compatibility.py",
            )
        },
        "seed": reference.BUDGET["seed"],
        "per_start_evaluations": list(LIMITS),
        "starts": 2,
        "point_share": solver.POINT_SHARE,
        "max_relative_weight_before_normalization": solver.MAX_WEIGHT,
        "splits": ["train"],
        "budget_controls": "Separate pooled fits on all training events",
        "diagnostic": "Restore unexcited T2 infusion coordinate to declared start",
    }, training


def _fit(job: tuple) -> tuple[str, str]:
    folder, key, binding, spec, train, policy, seed = job
    checkpoint(
        folder,
        key,
        binding,
        partial(solver.fit, spec, train, policy, seed=seed, limits=LIMITS),
    )
    return key, sealed_read(folder / f"{key}.json")["artifact_sha256"]


def _jobs(root: Path, plan: dict, training: dict):
    for name, fold in plan["folds"].items():
        rows = training[fold["task"]]
        train = [r for r in rows if r["trajectory_id"] in fold["fit_ids"]]
        for policy in fold["policies"]:
            key = f"{name}-{policy}"
            yield (
                root / "fits",
                key,
                content_hash([plan["artifact_sha256"], key]),
                fold["spec"],
                train,
                policy,
                plan["seed"],
            )

    for model, task in equations.TASKS.items():
        key = f"{model}-all-pooled"
        rows = training[task]
        yield (
            root / "fits",
            key,
            content_hash([plan["artifact_sha256"], key]),
            equations.build(model, rows),
            rows,
            "pooled",
            plan["seed"],
        )


def _forecast(fold: dict, rows: list, fit: dict, cap: str) -> dict:
    """Score a fixed start. Every parameter and normalization is fold-specific."""
    selected = fit["selected"][cap]
    if selected is None:
        return {"status": "no_eligible_start"}
    held = [r for r in rows if r["trajectory_id"] in fold["omitted"]]
    point = fit["starts"][selected["start"]][selected["cap"]]
    report = solver.replay(
        fold["spec"], _rows(held, "train"), point["parameters"], fit["scales"]
    )
    if report["status"] != "scored":
        return {"status": report["status"]}
    result = {
        "status": "scored",
        "metrics": metrics.evaluate(
            report["curves"], held, fit["scales"], fold["spec"]
        ),
        "grid_gap": report["maximum_scaled_grid_difference"],
        "curves": report["curves"],
    }

    if fold["task"] == equations.T2:
        train = [r for r in rows if r["trajectory_id"] in fold["fit_ids"]]
        if not any(any(r["inputs"][equations.meal.INFUSION]) for r in train):
            result["unexcited"] = _replay_infusion(
                fold["spec"], fit["scales"], point["parameters"], train, held
            )
    return result


def _replay_infusion(
    spec: dict, scales: dict, parameters: dict, train: list, held: list
) -> dict:
    """An equation-specific null-direction check. Keep the original forecasts."""
    start = spec["formula"]["parameters"]["iv"]
    nominal = parameters | {"iv": start}
    rows = _rows(train, "train")
    before = solver.replay(spec, rows, parameters, scales)
    after = solver.replay(spec, rows, nominal, scales)
    if before["status"] != "scored" or before != after:
        raise ValueError("Infusion coordinate changes the fitting replay")
    check = solver.replay(spec, _rows(held, "train"), nominal, scales)
    result = {
        "returned": parameters["iv"],
        "nominal": start,
        "training_replay_sha256": content_hash(before),
        "status": check["status"],
    }
    if check["status"] == "scored":
        result["metrics"] = metrics.evaluate(check["curves"], held, scales, spec)
    return result


def _summarize(root: Path, plan: dict, training: dict, frozen: dict) -> dict:
    results = {}
    for model in equations.TASKS:
        matching = {k: v for k, v in plan["folds"].items() if v["model"] == model}
        rows = training[equations.TASKS[model]]
        for policy in _policies(model):
            for cap in map(str, LIMITS):
                records, failures, diagnostic = {}, {}, {}
                calls = exhausted = 0
                for name, fold in matching.items():
                    key = f"{name}-{policy}"
                    rec = sealed_read(root / "fits" / f"{key}.json")
                    if rec["artifact_sha256"] != frozen["fits"][key]:
                        raise ValueError("Fit changed after freeze")
                    fit = rec["result"]
                    for start in fit["starts"]:
                        calls += start[cap]["calls"]
                        exhausted += int(start[cap]["stop"] == "budget")
                    report = checkpoint(
                        root / "assessment",
                        f"{key}-{cap}",
                        content_hash([frozen["artifact_sha256"], key, cap]),
                        partial(_forecast, fold, rows, fit, cap),
                    )
                    if report["status"] == "scored":
                        records.update(report["metrics"]["events"])
                        if "unexcited" in report:
                            diagnostic = report["unexcited"]
                    else:
                        failures[name] = report["status"]
                item = {
                    "calls": calls,
                    "exhausted": exhausted,
                    "starts": 2 * len(matching),
                    "failures": failures,
                    "events": records,
                }
                if not failures:
                    if records.keys() != {r["trajectory_id"] for r in rows}:
                        raise ValueError("Incomplete event coverage")
                    item["all"] = metrics.aggregate(records)
                    if equations.TASKS[model] == equations.T2:
                        if diagnostic.get("status") == "scored":
                            replacements = diagnostic["metrics"]["events"]
                            item["nominal_infusion"] = metrics.aggregate(
                                records | replacements
                            )
                        item["no_infusion"] = metrics.aggregate(
                            {
                                r["trajectory_id"]: records[r["trajectory_id"]]
                                for r in rows
                                if not any(r["inputs"][equations.meal.INFUSION])
                            }
                        )
                results[f"{model}-{policy}-{cap}"] = item
    return results


def run(root: Path, workers: int = 1) -> dict:
    """Seal the full fit roster before any omitted forecasts and allow exact resume."""
    with _lock(root):
        setup, training = _setup()
        plan = sealed_write(root / "plan.json", setup)
        jobs = list(_jobs(root, plan, training))
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                receipts = dict(pool.map(_fit, jobs))
        else:
            receipts = dict(map(_fit, jobs))
        if len(receipts) != len(jobs):
            raise ValueError("Duplicate fit identity")
        frozen = sealed_write(
            root / "frozen.json",
            {
                "plan": plan["artifact_sha256"],
                "fits": receipts,
            },
        )
        print(f"Frozen {len(receipts)} fits", flush=True)
        summary = _summarize(root, plan, training, frozen)
        return sealed_write(
            root / "summary.json",
            {
                "frozen": frozen["artifact_sha256"],
                "results": summary,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    args = parser.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
