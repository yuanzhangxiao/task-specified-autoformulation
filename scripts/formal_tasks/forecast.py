"""Forecast in the public notation without changing the fitted numerical model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.formal_task import Task
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import issue
from scripts.protected_rehearsal import predict

from . import positions

FORMAT = "public-symbols-1"
ROLES = {
    "inputs": "external_inputs",
    "initial": "targets",
    "covariates": "fixed_covariates",
    "auxiliaries": "auxiliaries",
}


def binding(task: Task, public: str, selection: str) -> dict:
    """Bind the declared order, roles and model together in one reviewed digest."""
    _, _, names = positions.number(task, [])
    body = {
        "format": FORMAT,
        "formal": task.model_dump(),
        "public": public,
        "selection": selection,
        "names": names,
    }
    return body | {"artifact_sha256": content_hash(body)}


def validate(contract: dict, expected: str) -> Task:
    """Reject even valid-looking permutations of the original declaration."""
    task = Task.model_validate(contract["formal"])
    if (
        contract != binding(task, contract["public"], contract["selection"])
        or contract["artifact_sha256"] != expected
    ):
        raise ValueError("Changed channel mapping or numerical model")
    return task


def requests(task: Task, schedules: list[dict]) -> list[dict]:
    """Permit scheduled signals, fixed quantities and measured initial values."""
    if not isinstance(schedules, list) or not schedules:
        raise ValueError("Supply one or more schedules")
    _, _, names = positions.number(task, [])
    translate = {x: k for k, x in names.items()}
    layout = {k: sorted(task.names(role)) for k, role in ROLES.items()}
    out = []
    for sample in schedules:
        issue.validate(layout, sample)
        out.append(
            {
                "time": sample["time"],
                **{
                    role: {translate[k]: v for k, v in sample[role].items()}
                    for role in ROLES
                },
            }
        )
    return out


def forecast(directory: Path, contract: dict, expected: str, schedules: list) -> dict:
    """Return named curves and the digest of their complete numerical receipts."""
    task = validate(contract, expected)
    encoded = requests(task, schedules)
    model = predict.load(directory, contract["selection"])
    if model[1]["public"] != contract["public"]:
        raise ValueError("Model does not belong to the declared task")
    names = contract["names"]
    receipts, predictions = [], []
    for event, converted in zip(schedules, encoded, strict=True):
        record = predict.one(*model, converted)
        receipts.append(record)
        if (
            record["design"] != content_hash(converted)
            or record["predicted"].keys() != converted["initial"].keys()
        ):
            raise ValueError("Different prediction request or incomplete output")
        predictions.append(
            {
                "design": content_hash(event),
                "receipt": content_hash(record),
                "fallback": record["fallback"],
                "predicted": {names[k]: v for k, v in record["predicted"].items()},
            }
        )
    return {
        "binding": expected,
        "selection": contract["selection"],
        "numerical_receipts": content_hash(receipts),
        "predictions": predictions,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "binding", "requests", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--expected", required=True, help="Expected digest of the binding")
    args = cli.parse_args()
    result = forecast(
        args.model,
        sealed_read(args.binding),
        args.expected,
        json.loads(args.requests.read_text()),
    )
    sealed_write(args.out, result)
    print(
        {"events": len(result["predictions"]), "digest": result["numerical_receipts"]}
    )
