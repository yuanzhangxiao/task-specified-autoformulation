"""Run deterministic admission, fit, selection, locked refit and evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autoformalism.expressions.diagnostics import ModelValidationError
from autoformalism.llm.staged_topology import atomic_json
from autoformalism.research import (
    grouped_incidence,
    prose_reader,
    trajectory_function_fitting,
)
from autoformalism.research import (
    public_age_ode as ode,
)
from autoformalism.research.grouped_incidence import Bands
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts import public_age_proposals as study

FAILURES = (
    ArithmeticError,
    ModelValidationError,
    ValueError,
    RuntimeError,
    RecursionError,
)


def incumbent(message: str, train: Bands) -> str:
    """Probe the existing field readers with the public text and channel roles."""
    row = {
        "trajectory_id": "train_population",
        "time": list(np.arange(27.5, 65, 5)),
        "targets": {"incidence": train.observed.tolist()},
        "inputs": {},
        "auxiliaries": {},
        "covariates": {},
    }
    found = prose_reader.incumbent(message, [row])
    return found[0] if found else "abstain"


def screen(reply: dict, train: Bands, selection: Bands) -> dict:
    """Only the fitting subset enters parameter estimation."""
    result = {}
    stage = "invalid"
    try:
        result["spec"] = ode.specification(reply)
        stage = "fit_failed"
        result["estimate"] = ode.fit(result["spec"], train, study.PLAN)
        stage = "selection_failed"
        result["forecast"] = ode.forecast(
            result["spec"], result["estimate"], selection.start + len(selection.cases)
        )
        result["fit"] = ode.score(train, result["forecast"])
        result["selection"] = ode.score(selection, result["forecast"])
    except FAILURES as exc:
        return result | {"status": stage, "reason": str(exc)[:400]}
    return result | {"status": "eligible"}


def choose(records: dict) -> dict:
    """Rank within each arm separately. A failed arm explicitly abstains."""
    return {
        arm: min(
            (
                k
                for k, v in records.items()
                if k.startswith(arm) and v["status"] == "eligible"
            ),
            key=lambda k: (records[k]["selection"]["deviance"], k),
            default=None,
        )
        for arm in study.PLAN["arms"]
    }


def _save_once(path: Path, value: dict) -> None:
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Changed frozen record {path}")
    else:
        atomic_json(path, value)


def _checkpoint(path: Path, key: str, action) -> dict:
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["key"] != key or content_hash(saved["result"]) != saved["digest"]:
            raise ValueError(f"Incorrect checkpoint {path}")
        return saved["result"]
    result = action()
    atomic_json(path, {"key": key, "result": result, "digest": content_hash(result)})
    return result


def refit(record: dict, data: Bands) -> dict:
    """Lock a forecast without observing the older measurements."""
    try:
        spec = record["spec"]
        estimate = ode.fit(spec, data, study.PLAN)
        forecast = ode.forecast(spec, estimate, 17)
        return {
            "status": "forecast",
            "estimate": estimate,
            "forecast": forecast,
            "fit": ode.score(data, forecast),
        }
    except FAILURES as exc:
        return {"status": "refit_failed", "reason": str(exc)[:400]}


def experiment(table: Path, batch: Path, root: Path) -> dict:
    """Require the exact public packet and verified completion of all draws."""
    if not (batch / "design.json").is_file():
        raise ValueError("Missing design")
    plan = study.prepare(table, batch)
    audit = api.audit(batch)
    if any(v["status"] in {"pending", "reserved"} for v in audit.values()):
        raise ValueError("Incomplete batch")
    answers = api.responses(batch)
    data = study.counts(table)
    train, selection = data.subset(0, 8), data.subset(8, 10)
    packets = study.packets(train)
    policy = {
        "request": plan,
        "design": json.loads((batch / "design.json").read_text()),
        "answers": content_hash(answers),
        "versions": {k: version(k) for k in ("numpy", "scipy", "casadi")},
        "source": {
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in [
                __file__,
                study.__file__,
                ode.__file__,
                grouped_incidence.__file__,
                trajectory_function_fitting.__file__,
            ]
        },
    }
    _save_once(root / "policy.json", policy)
    records = {}
    for label in sorted(audit):
        if label not in answers:
            records[label] = {"status": audit[label]["status"]}
            continue
        records[label] = _checkpoint(
            root / "candidates" / f"{label}.json",
            content_hash([policy, label]),
            lambda label=label: screen(answers[label], train, selection),
        )
    chosen = choose(records)
    _save_once(
        root / "selection.json", {"winner": chosen, "records": content_hash(records)}
    )
    forecasts = {}
    for label in chosen.values():
        if label:
            forecasts[label] = _checkpoint(
                root / "refits" / f"{label}.json",
                content_hash([policy, label, "refit"]),
                lambda label=label: refit(records[label], data.subset(0, 10)),
            )
    _save_once(root / "locked.json", forecasts)
    for row in forecasts.values():
        if row["status"] == "forecast":
            row["evaluation"] = ode.score(data.subset(10, 12), row["forecast"])
    readers = {
        k: incumbent(packets[k + "00"]["messages"][-1]["content"], train)
        for k in chosen
    }
    summary = {
        "incumbent": readers,
        "winner": chosen,
        "completion": audit,
        "counts": {
            arm: dict(
                Counter(v["status"] for k, v in records.items() if k.startswith(arm))
            )
            for arm in chosen
        },
        "records": records,
        "forecasts": forecasts,
    }
    atomic_json(root / "summary.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("table", type=Path)
    cli.add_argument("batch", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    result = experiment(args.table, args.batch, args.out)
    print(
        json.dumps(
            {k: result[k] for k in ("incumbent", "counts", "winner", "forecasts")},
            indent=2,
        )
    )
