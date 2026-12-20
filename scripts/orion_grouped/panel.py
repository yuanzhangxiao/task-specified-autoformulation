"""Lock inner predictions, choose on fitting data, then lock and score outer curves."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_extrapolation import train
from scripts.graph_findings import replay
from scripts.graph_release import locks, release
from scripts.orion_feedback.data import prepare
from scripts.orion_nested import model, panel

from . import choice, cold

STAGES = ("inner", "select", "freeze", "score")


def identity():
    return {
        "cold": cold.identity(),
        "nested": model.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (Path(__file__), Path(choice.__file__), Path(replay.__file__))
        },
    }


def _record(path: Path, value: dict, create: bool):
    """A later stage may verify, but never create, a required earlier receipt."""
    expected = locks.plain(value)
    if create:
        return sealed_write(path, expected)
    saved = sealed_read(path)
    if saved["artifact_sha256"] != content_hash(expected):
        raise ValueError(f"Unexpected receipt for {path.name}")
    return saved


def _stage(directory, name, key, compute, create):
    if create:
        locks.stage(directory, name, key, compute)
    record = sealed_read(directory / (name + ".json"))
    if record["plan"] != key:
        raise ValueError("Wrong parent for " + name)
    return record["value"]


def _ledger(root, jobs, fits, pin, create):
    records = {}
    for tag, path, job, scope in jobs:
        if "fallback" in scope:
            records[tag] = {}
            continue
        _, rows = train.complement(path, job)
        d = scope["design"]
        key = content_hash([pin, tag, d])
        records[tag] = _stage(
            root / tag,
            "inner",
            key,
            lambda r=rows, s=d: model.inner_requests(r, s, fits),
            create,
        )
    return _record(root / "inner.json", {"plan": pin, "predictions": records}, create)


def _selection(root, parent, supplement, paths, schema, plans, jobs, ledger, create):
    sources, receipts = choice.verify_sources(parent, supplement, paths, schema, plans)
    records = {}
    for tag, path, job, scope in jobs:
        _, rows = train.complement(path, job)
        fits = choice.outer(parent, supplement, tag, rows, scope["mode"], receipts)
        records[tag] = choice.decide(rows, scope, ledger["predictions"][tag], fits)
    return _record(
        root / "decisions.json",
        {"inner": ledger["artifact_sha256"], "sources": sources, "records": records},
        create,
    )


def _issue(record, request):
    """Issue one prediction per endpoint. Policies just point to an endpoint."""
    values = {}
    for family, fit in record["models"].items():
        try:
            values[family] = {"predicted": model.issue(fit, request, family)}
        except (ArithmeticError, ValueError) as exc:
            values[family] = {"failure": str(exc)}
    return {"request": content_hash(request), "values": values}


def _forecast(root, jobs, decisions, create):
    records = {}
    seen = set()
    for tag, path, job, _ in jobs:
        record = decisions["records"][tag]
        requested = {
            r["trajectory_id"]: inputs(r)
            for r in release.packet(path)[1]
            if r["trajectory_id"] in job["omit"]
        }
        if sorted(requested) != sorted(job["omit"]):
            raise ValueError("Wrong schedule roster")
        forecasts = {}
        for event, req in requested.items():
            if (path.name, event) in seen:
                raise ValueError("Duplicate omitted event")
            seen.add((path.name, event))
            key = content_hash([decisions["artifact_sha256"], tag, event, req])
            item = _stage(
                root / tag,
                "forecast-" + content_hash(event),
                key,
                lambda r=record, q=req: _issue(r, q),
                create,
            )
            if (
                item["request"] != content_hash(req)
                or item["values"].keys() != cold.KINDS.keys()
            ):
                raise ValueError("Invalid forecast receipt")
            forecasts[event] = item
        records[tag] = forecasts
    return _record(
        root / "predictions.json",
        {"decisions": decisions["artifact_sha256"], "records": records},
        create,
    )


def _errors(row, sd, target, decision, item):
    """Compare with an adaptive solver independently of omitted target values."""
    request = inputs(row)
    if item["request"] != content_hash(request):
        raise ValueError("Different request")
    errors = {None: None}
    gaps = {}
    for family, value in item["values"].items():
        if "failure" in value:
            errors[family] = None
            continue
        predicted = value["predicted"]
        y = predicted[target]
        if len(y) != len(row["time"]) or y[0] != request["initial"][target]:
            raise ValueError("Misaligned grid or start")
        independently = replay.loop(
            decision["models"][family], request, inhibitor=family == "v4"
        )
        gaps[family] = replay.difference(predicted, independently, {target: sd})[target]
        residual = np.subtract(y[1:], row["targets"][target][1:]) / sd
        errors[family] = float(np.mean(residual**2))
        if not np.isfinite(errors[family]):
            raise ValueError("Nonfinite score")
    return {
        "nmse": {a: errors[f] for a, f in decision["choices"].items()},
        "replay_sd": gaps,
    }


def _score(root, jobs, decisions, forecasts):
    cases = {}
    for tag, path, job, _ in jobs:
        _, rows = train.complement(path, job)
        _, target, scale, _ = prepare(rows)
        decision = decisions["records"][tag]
        events = {}
        for row in release.packet(path)[1]:
            i = row["trajectory_id"]
            if i in job["omit"]:
                item = forecasts["records"][tag][i]
                events[i] = _errors(row, scale["output"], target, decision, item)
        packet = cases.setdefault(path.name, {"folds": {}, "events": {}})
        packet["events"].update(events)
        packet["folds"][tag.split("/")[-1]] = panel.describe(events)
    for packet in cases.values():
        packet["summary"] = panel.describe(packet["events"])
    return sealed_write(
        root / "scores.json",
        {"predictions": forecasts["artifact_sha256"], "cases": cases},
    )


def run(
    stage: str,
    root: Path,
    inner: Path,
    parent: Path,
    supplement: Path,
    paths: list[Path],
):
    """Each invocation revalidates the prior fitting and decision chain."""
    if stage not in STAGES:
        raise ValueError("Unknown stage")
    cold.separate(root, [inner, parent, supplement, *paths])
    with _lock(root):
        code = identity()
        schema, work = cold.config(parent, paths)
        complete, fits = choice.inner(inner, schema, work)
        pin = locks.pin(root, {"cold": complete, "scopes": schema["scopes"]}, code)
        plans = sealed_read(parent / "plan.json")["config"]["tasks"]
        jobs = [
            (tag, p, job, schema["scopes"][tag])
            for tag, p, job in train.cases(paths, plans)
            if "excluded" not in schema["scopes"][tag]
        ]
        ledger = _ledger(root, jobs, fits, pin, stage == "inner")
        if stage == "inner":
            return ledger
        selected = _selection(
            root,
            parent,
            supplement,
            paths,
            schema,
            plans,
            jobs,
            ledger,
            stage == "select",
        )
        if stage == "select":
            return selected
        curves = _forecast(root, jobs, selected, stage == "freeze")
        if code != identity():
            raise ValueError("Changed implementation during execution")
        if stage == "freeze":
            return curves
        return _score(root, jobs, selected, curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    for name in ("root", "inner", "parent", "supplement"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("public", nargs="+", type=Path)
    a = parser.parse_args()
    receipt = run(a.stage, a.root, a.inner, a.parent, a.supplement, a.public)
    print(a.stage, receipt["artifact_sha256"])


if __name__ == "__main__":
    main()
