"""Run and audit one charged numerical invitation, shared only for identical inputs."""

from __future__ import annotations

import fcntl
import time
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.process_evidence import loss, optimize, study

from . import evidence, invitations


def recipe(option: dict) -> dict:
    """Remove provenance before optimization. A different start gets a distinct key."""
    return {
        k: option[k] for k in ("model", "readout", "initial", "start") if k in option
    }


def evaluate(t, ctx, inputs: dict) -> dict:
    """Only the first eligible endpoint is available from one optimization."""
    record = optimize.attempt(t.brief, t.data, inputs, [], budget=loss.LIMIT)
    assessed = None
    if not record["result"]["issues"]:
        assessed = evidence.evaluate(t, ctx, record)
    return locks.plain(record | {"assessment": assessed})


def check(row: dict, inputs: dict, stamp: str) -> None:
    study.charge(inputs, row, stamp)
    result = row["result"]
    metrics = row["diagnostic"]
    if (
        bool(result["issues"]) == (row["assessment"] is not None)
        or not 1 <= metrics["calls"] <= loss.LIMIT
        or metrics["work"]["whole"]["calls"] < 1
    ):
        raise ValueError("Inconsistent eligibility or work accounting")
    if row["assessment"] is not None and result["loss"] != row["assessment"]["loss"]:
        raise ValueError("Inconsistent loss")


def receipt(folder: Path, stamp: str, inputs: dict) -> dict:
    item = sealed_read(folder / (stamp + ".json"))
    check(item, inputs, stamp)
    return item


def cached(folder: Path, stamp: str, compute, *, verify: bool):
    """Serialize concurrent equal requests. Timing stays outside the scientific hash."""
    path = folder / (stamp + ".json")
    if verify:
        if not path.is_file():
            raise ValueError("Missing numerical invitation")
        return sealed_read(path)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ("lock-" + stamp[:2])).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if path.is_file():
            return sealed_read(path)
        start = time.monotonic()
        record = compute()
        elapsed = time.monotonic() - start
        obj = ids.write(path, record | {"plan": stamp})
        ids.write(
            folder / "times" / path.name, {"fit": obj[ids.DIGEST], "seconds": elapsed}
        )
        return obj


def attach(record: dict, option: dict, parent: dict, prior: dict) -> dict:
    """Do not discard a failed attempt. Protect all previous binding claims."""
    values = {k: record[k] for k in ("assessment", "diagnostic", "result")}
    a = values["assessment"]
    changes = None
    if a:
        via = option["parent"]
        before = parent if via == "root" else prior[via]["assessment"]
        changes = invitations.certified(parent, before, a)
    return values | {
        "change": changes,
        "option": option,
        "receipt": record[ids.DIGEST],
        "stamp": record["plan"],
    }


def run(
    t,
    ctx,
    plan: str,
    folder: Path,
    option: dict,
    parent: dict,
    prior: dict,
    verify=False,
):
    inputs = recipe(option)
    stamp = ids.content_hash([plan, inputs])
    row = cached(folder, stamp, lambda: evaluate(t, ctx, inputs), verify=verify)
    check(row, inputs, stamp)
    return attach(row, option, parent, prior)
