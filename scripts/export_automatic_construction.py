"""Portable training choices with fitted parameters and no validation data."""

from __future__ import annotations

import argparse
from math import isclose
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.research.trajectory_function_fitting import validate_formula
from scripts import run_automatic_construction as construction


def export(root: Path) -> dict:
    """Replay each selected equation on its public training split before export."""
    plan, receipts, frozen = construction.verified(root)
    settings = plan["settings"]
    models = {}
    for task, key in frozen["leaders"].items():
        if key is None:
            models[task] = {"status": "abstain", "reason": "no qualifying training fit"}
            continue
        entry = settings["inputs"][task]
        contract = entry["contract"]
        job = plan["candidates"][key]
        spec = job["spec"]
        receipt = receipts[key]
        audit, fit = receipt["audit"], receipt["fit"]
        formula = validate_formula(
            spec["graph"], spec["formula"] | {"parameters": fit["parameters"]}
        )
        train = construction.events(
            construction.PUBLIC / contract["benchmark_id"], "train"
        )
        replayed = checks.replay(
            spec | {"formula": formula}, fit, train, "train", contract
        )
        if (
            audit["reasons"]
            or replayed["reasons"]
            or not isclose(replayed["nmse"], audit["nmse"], rel_tol=1e-9, abs_tol=1e-15)
        ):
            raise ValueError(f"Cannot reproduce the selected training fit for {task}")
        used = audit["features"]["external_inputs_by_target"]
        models[task] = {
            "id": key,
            "status": "development_forecast",
            "benchmark_id": contract["benchmark_id"],
            "training_sha256": entry["training"],
            "receipt_sha256": receipt["artifact_sha256"],
            "targets": contract["targets"],
            "external_inputs_by_target": used,
            "ignored_external_inputs": sorted(
                set(contract["external_inputs"]).difference(*used.values())
            ),
            "strict_pointwise_excluded": job["preflight"]["strict_pointwise_excluded"],
            "training_nmse": audit["nmse"],
            "training_scales": fit["scales"],
            "family": spec["family"],
            "graph": spec["graph"],
            "fitted_formula": formula,
            "initial_parameter_guess": spec["formula"]["parameters"],
        }
    return sealed_write(
        root / "training_choices.json",
        {
            "protocol": "automatic-construction-training-choices-1",
            "scope": "Training forecasts only. No independent mechanism certification.",
            "freeze_sha256": frozen["artifact_sha256"],
            "budget": settings["budget"],
            "runtime": settings["runtime"],
            "models": models,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=construction.ROOT)
    args = parser.parse_args()
    result = export(args.root)
    print({k: v.get("id", v["status"]) for k, v in result["models"].items()})
