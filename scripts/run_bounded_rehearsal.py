"""Freeze training decisions before forecasting two public validation splits."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.rebuttal.staged_topology_campaign import runtime_source_hash
from autoformalism.research.rehearsal_portfolio import select_portfolio
from autoformalism.staged_topology import content_hash

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "output/bounded-rehearsal-v1"
POLICY = {
    "protocol": "bounded-public-task-rehearsal-v1",
    "nonlinear_fit_slots": 2,
    "max_evaluations_per_candidate_fit": 1200,
    "revision_rounds": 1,
    "report_limit": 3,
    "event_nmse_margin": 0.01,
    "minimum_improved_events": 2,
    "comparison": "Forecast each retained model and control on all validation events.",
    "stop": "Stop after one allocation, fitting and validation pass.",
    "scope": "Two tasks with registered parent structures and eligible equation roles.",
}


def adapters() -> dict:
    from scripts import bounded_rehearsal_cstr, bounded_rehearsal_t2

    return {"cstr": bounded_rehearsal_cstr, "t2": bounded_rehearsal_t2}


def execution_identity() -> dict:
    """Pin fitting and forecasting code independently of a reporting-only commit."""
    scripts = ROOT / "scripts"
    pending = [Path(__file__).resolve()]
    paths: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in paths:
            continue
        paths.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                imports = (
                    [f"scripts.{alias.name}" for alias in node.names]
                    if node.module == "scripts"
                    else [node.module or ""]
                )
            elif isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            else:
                continue
            for module in imports:
                if module.startswith("scripts."):
                    dependency = scripts / (module.split(".")[1] + ".py")
                    if dependency.is_file():
                        pending.append(dependency)
    return {
        "src": runtime_source_hash(),
        "drivers": content_hash(
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        ),
        "packages": {p: version(p) for p in ("numpy", "scipy", "pandas")},
    }


def prepare(root: Path, methods: dict, identity: dict) -> dict:
    """Register the trial from public specifications and training inputs."""
    return sealed_write(
        root / "plan.json",
        {
            "policy": POLICY,
            "implementation": identity,
            "tasks": {name: method.plan() for name, method in sorted(methods.items())},
        },
    )


def linked(path: Path, **expected: str) -> dict:
    value = sealed_read(path)
    if any(value.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Receipt does not match frozen inputs: {path}")
    return value


def training_receipt(root: Path, name: str, plan_hash: str) -> dict:
    return linked(root / name / "training.json", plan=plan_hash)


def freeze(root: Path, methods: dict, plan: dict) -> dict:
    """Seal all choices and fitted coefficients before either validation split."""
    decisions = {}
    for name, adapter in sorted(methods.items()):
        directory = root / name
        path = directory / "training.json"
        if path.exists():
            train = training_receipt(root, name, plan["artifact_sha256"])
        else:
            directory.mkdir(parents=True, exist_ok=True)
            receipt = adapter.train(directory, plan["tasks"][name])
            train = sealed_write(
                path, {"result": receipt, "plan": plan["artifact_sha256"]}
            )
        result = train["result"]
        selection = select_portfolio(
            result["candidates"],
            limit=POLICY["report_limit"],
            nmse_margin=POLICY["event_nmse_margin"],
        )
        selected = list(selection["portfolio"])
        control = result["control"]
        if result["candidates"][control]["valid"] and control not in selected:
            selected.append(control)
        if any(
            k not in result["models"] or not result["equations"].get(k)
            for k in selected
        ):
            raise ValueError(
                "A selected hypothesis is missing its fitted model or equation"
            )
        target_error = {
            target: fmean(events.values())
            for target, events in result.get("parent_target_errors", {}).items()
            if events
        }
        decision = sealed_write(
            directory / "decision.json",
            {
                "training": train["artifact_sha256"],
                "selection": selection,
                "forecast_ids": selected,
                "control": control,
                "revision_target": result.get("target"),
                "parent_mean_event_nmse_by_target": target_error,
            },
        )
        decisions[name] = decision["artifact_sha256"]
    return sealed_write(
        root / "choices.json", {"plan": plan["artifact_sha256"], "decisions": decisions}
    )


def load_choices(root: Path, methods: dict, plan: dict) -> tuple[dict, dict]:
    choices = linked(root / "choices.json", plan=plan["artifact_sha256"])
    if set(choices["decisions"]) != set(methods) or set(methods) != set(plan["tasks"]):
        raise ValueError("Incomplete frozen task roster")
    tasks = {}
    for name in methods:
        train = training_receipt(root, name, plan["artifact_sha256"])
        decision = linked(
            root / name / "decision.json",
            training=train["artifact_sha256"],
            artifact_sha256=choices["decisions"][name],
        )
        tasks[name] = (train["result"], decision)
    return choices, tasks


def _valid_series(time: list, curves: dict) -> bool:
    return (
        len(time) >= 2
        and all(math.isfinite(v) for v in time)
        and all(a < b for a, b in pairwise(time))
        and bool(curves)
        and all(
            len(y) == len(time) and all(math.isfinite(v) for v in y)
            for y in curves.values()
        )
    )


def forecast_all(root: Path, methods: dict, plan: dict) -> dict:
    """Write all blind-to-outcome forecasts before releasing validation observations."""
    choices, tasks = load_choices(root, methods, plan)
    receipts = {}
    for name, adapter in sorted(methods.items()):
        train, decision = tasks[name]
        inputs = adapter.validation_inputs()
        if not inputs:
            raise ValueError(f"Empty validation schedule for {name}")
        receipts[name] = {}
        for key, model_input in sorted(inputs.items()):
            t = list(model_input["time"])
            receipts[name][key] = {}
            for model_id in decision["forecast_ids"]:
                model = train["models"][model_id]
                path = root / name / "forecasts" / key / f"{model_id}.json"
                refs = {
                    "decision": decision["artifact_sha256"],
                    "inputs": content_hash(model_input),
                    "model": content_hash(model),
                }
                if path.exists():
                    row = linked(path, **refs)
                else:
                    try:
                        curves = adapter.forecast(model, model_input)
                        if not _valid_series(t, curves):
                            raise ValueError(
                                "Nonfinite, incomplete or misaligned forecast"
                            )
                        payload = {"status": "forecast", "curves": curves}
                    except (ArithmeticError, ValueError, RuntimeError) as error:
                        payload = {"status": "forecast_failed", "reason": str(error)}
                    row = sealed_write(path, {**refs, "time": t, **payload})
                receipts[name][key][model_id] = row["artifact_sha256"]
    return sealed_write(
        root / "forecasts.json",
        {"choices": choices["artifact_sha256"], "receipts": receipts},
    )


def assess(root: Path, methods: dict, plan: dict) -> dict:
    """Verify all forecast receipts before reading validation responses."""
    choices, tasks = load_choices(root, methods, plan)
    manifest = linked(root / "forecasts.json", choices=choices["artifact_sha256"])
    if set(manifest["receipts"]) != set(tasks):
        raise ValueError("Missing task forecasts")
    forecasts = {}
    for name, (train, decision) in tasks.items():
        forecasts[name] = {}
        if not manifest["receipts"][name]:
            raise ValueError("Missing validation events")
        for event, hashes in manifest["receipts"][name].items():
            if set(hashes) != set(decision["forecast_ids"]):
                raise ValueError("Incomplete forecast roster")
            forecasts[name][event] = {
                key: linked(
                    root / name / "forecasts" / event / f"{key}.json",
                    artifact_sha256=digest,
                    decision=decision["artifact_sha256"],
                    model=content_hash(train["models"][key]),
                )
                for key, digest in hashes.items()
            }
    by_task = {}
    for name, adapter in sorted(methods.items()):
        train, decision = tasks[name]
        observations = adapter.validation_observations()
        if set(observations) != set(forecasts[name]):
            raise ValueError(f"Validation event identifiers differ for {name}")
        sealed_write(
            root / name / "observations.json",
            {"validation": observations, "forecasts": manifest["artifact_sha256"]},
        )
        results = {key: {} for key in decision["forecast_ids"]}
        for event, measured in sorted(observations.items()):
            if not _valid_series(measured["time"], measured["targets"]):
                raise ValueError(f"Invalid measurements in {name}/{event}")
            for key, row in forecasts[name][event].items():
                if row["time"] != measured["time"]:
                    raise ValueError(f"Forecast time grid differs in {name}/{event}")
                if row["status"] == "forecast_failed":
                    result = {"status": row["status"], "reason": row["reason"]}
                else:
                    if set(row["curves"]) != set(measured["targets"]):
                        raise ValueError(f"Forecast targets differ in {name}/{event}")
                    result = adapter.score(
                        train["models"][key], measured, row["curves"]
                    )
                    if not math.isfinite(result["nmse"]) or result["nmse"] < 0:
                        raise ValueError(f"Invalid validation score in {name}/{event}")
                    result = {**result, "status": "scored"}
                results[key][event] = result
        scores = {}
        for key, events in results.items():
            ok = [v for v in events.values() if v["status"] == "scored"]
            features = sorted({k for v in ok for k in v["features"]})
            scores[key] = {
                "events": events,
                "scored": len(ok),
                "expected": len(events),
                "mean_event_nmse": fmean(v["nmse"] for v in ok)
                if len(ok) == len(events)
                else None,
                "features": {
                    f: {
                        "passed": sum(v["features"].get(f) is True for v in ok),
                        "assessed": sum(v["features"].get(f) is not None for v in ok),
                    }
                    for f in features
                },
            }
        by_task[name] = {
            "control": train["control"],
            "portfolio": decision["selection"]["portfolio"],
            "representative": decision["selection"]["representative"],
            "scores": scores,
        }
    return sealed_write(
        root / "summary.json",
        {
            "forecasts": manifest["artifact_sha256"],
            "choices": choices["artifact_sha256"],
            "tasks": by_task,
            "test_data_opened": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["plan", "freeze", "forecast", "assess", "run"],
        default="run",
        nargs="?",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    methods = adapters()
    with _lock(args.output):
        plan = prepare(args.output, methods, execution_identity())
        stages = {"freeze": freeze, "forecast": forecast_all, "assess": assess}
        for name, action in stages.items():
            if args.stage in ("run", name):
                result = action(args.output, methods, plan)
                print(
                    json.dumps({"stage": name, "sha256": result["artifact_sha256"]}),
                    flush=True,
                )
        if args.stage == "plan":
            print(plan["artifact_sha256"])


if __name__ == "__main__":
    main()
