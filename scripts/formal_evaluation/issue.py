"""Forecast-only process. Neither a truth path nor a scoring callback is accepted."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_tasks import forecast
from scripts.graph_family.train import execute
from scripts.graph_release import guard_replay, locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import detached, predict

from . import freeze, requests
from . import identity as ids


def _compute(model: tuple, schedule: dict) -> dict:
    """All numerical fallbacks are inside the frozen predictor, before scoring."""
    try:
        return locks.plain(predict.one(*model, schedule))
    except ValueError as exc:
        if str(exc) != "No numerical trajectory consistent with measured starts":
            raise
        reason = str(exc)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        reason = type(exc).__name__
    return {"design": content_hash(schedule), "failed": reason}


def _check(record: dict, schedule: dict, domains: dict) -> None:
    if record["design"] != content_hash(schedule):
        raise ValueError("Prediction used a different schedule")
    if "failed" in record:
        ids.exact(record, {"design", "failed"})
        if not isinstance(record["failed"], str) or not record["failed"]:
            raise ValueError("Unexplained numerical failure")
        return
    if type(record.get("fallback")) is not bool or not record.get("model"):
        raise ValueError("Missing numerical provenance")
    ids.exact(record["predicted"], set(schedule["initial"]))
    for key, series in record["predicted"].items():
        requests._check_curve(series, len(schedule["time"]))
        guard_replay.validate(series, domains[key])


def _task(
    directory: Path, out: Path, bind: dict, batch: list[dict], pin: str
) -> list[dict]:
    """A worker gets one fitted rule and its numerical requests, without labels."""
    model = predict.load(directory, bind["selection"])
    if model[1]["public"] != bind["public"]:
        raise ValueError("Wrong numerical packet")
    domains = model[2][model[1]["order"][0]]["domains"]
    receipts = []
    with _lock(out):
        for index, design in enumerate(batch):
            key = content_hash([pin, bind[ids.DIGEST], index, design])
            record = locks.stage(
                out,
                f"event-{index}",
                key,
                lambda row=design: _compute(model, row),
            )
            _check(record, design, domains)
            receipts.append(record)
    return receipts


def validate(method: dict, request: dict, issued: dict) -> None:
    """Check the full inventory and every prediction before releasing outcomes."""
    ids.exact(issued, {"method", "request", "predictions", ids.DIGEST})
    designs = requests.schedules(method, request)
    if (
        issued["method"] != method[ids.DIGEST]
        or issued["request"] != request[ids.DIGEST]
        or issued["predictions"].keys() != designs.keys()
    ):
        raise ValueError("Different evaluation or incomplete forecast roster")
    for spec in method["tasks"].values():
        bind = spec["binding"]
        task = forecast.validate(bind, bind[ids.DIGEST])
        tag = bind["public"]
        domains = {
            k: task.domains[v] for k, v in bind["names"].items() if v in task.domains
        }
        for row, record in zip(designs[tag], issued["predictions"][tag], strict=True):
            _check(record, row, domains)
            if "failed" in record:
                continue
            used = {
                "model": record["model"],
                "choice": record.get("primary"),
                "method": record.get("method"),
                "graph": content_hash(record["review"]),
            }
            routes = spec["routes"]
            if used not in routes or record["fallback"] != (used != routes[0]):
                raise ValueError("Forecast used a different model or fallback order")


def issue(
    directory: Path,
    expected: str,
    schedules: Path,
    batch_id: str,
    out: Path,
    workers: int = 1,
) -> dict:
    """The commitment covers even events that exhaust the entire fallback order."""
    cold.separate(out, [directory, schedules])
    method = freeze.load(directory, expected)
    public = ids.read(schedules, batch_id)
    designs = requests.schedules(method, public)
    with _lock(out), TemporaryDirectory(dir=out) as folder:
        pin = ids.write(out / "plan.json", {"method": expected, "request": batch_id})
        detached.unpack(directory / "MODELS.zip", Path(folder), method["manifest"])
        jobs = {}
        for spec in method["tasks"].values():
            bind = spec["binding"]
            tag = bind["public"]
            jobs[tag] = (
                Path(folder) / tag,
                out / "checkpoints" / tag,
                bind,
                designs[tag],
                pin[ids.DIGEST],
            )
        records = execute(_task, jobs, workers)
        result = {"method": expected, "request": batch_id, "predictions": records}
        validate(method, public, result | {ids.DIGEST: content_hash(result)})
        if method != freeze.load(directory, expected):
            raise ValueError("Changed inputs during forecast")
        return ids.write(out / "predictions.json", result)
