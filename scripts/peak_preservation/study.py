"""A separately locked continuation of the peak and timing experiment."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.shape_response import study

from . import fit


def identity():
    return {
        "initial": study.identity(),
        "fitting": fit.identity(),
        "driver": content_hash(Path(__file__).read_text()),
    }


def _inputs(job, initial):
    key, rows, requests = job
    folder = initial / key
    rec = sealed_read(folder / "record.json")
    first = sealed_read(folder / "fit/export.json") if "export" in rec else None
    return key, rec, first, rows, requests


def _one(job, *, root, initial, plan):
    key, source, first, rows, requests = _inputs(job, initial)
    folder = root / key
    with _lock(folder):
        basic = {
            "plan": plan,
            "first": source["artifact_sha256"],
            "requests": content_hash(requests),
        }
        record = {"status": "unchanged", "reason": source["reason"]}
        if first is not None:
            result = fit.fitting(folder / "fit", first, rows)
            fit.verify(result, first, rows)
            value = fit.attempts(result, requests)
            pred = sealed_write(folder / "predictions.json", {"value": value, **basic})
            record = {
                "export": result["artifact_sha256"],
                "predictions": pred["artifact_sha256"],
                "status": result["status"],
                "reason": result["reason"],
                "choice": result["choice"],
                "before": result.get("previous"),
            }
        emitted = sealed_write(folder / "record.json", basic | record)
        return (
            key,
            emitted["artifact_sha256"],
            record.get("choice") or record["reason"] or record["status"],
        )


def _roster(initial, prior, paths):
    src = study.verify(initial, prior, paths)
    return {
        "previous": src["artifact_sha256"],
        "config": sealed_read(initial / "plan.json")["config"],
    }


def cases(paths, prior, config):
    for key, _, _, _, _, rows, req in study.jobs(paths, prior, config):
        yield key, rows, req


def run(root, initial, prior, paths, workers):
    if (
        workers < 1
        or not paths
        or any(
            p.resolve().is_relative_to(root.resolve())
            or root.resolve().is_relative_to(p.resolve())
            for p in [initial, prior, *paths]
        )
    ):
        raise ValueError("Keep output separate and specify sources and workers")
    roster = _roster(initial, prior, paths)
    with _lock(root):
        code = identity()
        plan = locks.pin(root, roster, code)
        results = {}
        choices = Counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            worker = partial(_one, root=root, initial=initial, plan=plan)
            for key, digest, choice in pool.map(
                worker, cases(paths, prior, roster["config"])
            ):
                results[key] = digest
                choices[choice] += 1
                if choice != "no_repeated_one_sided_input":
                    print(key, choice, flush=True)
        if code != identity() or roster != _roster(initial, prior, paths):
            raise ValueError("Implementation or fitting source changed")
        return sealed_write(
            root / "locked.json",
            {"plan": plan, "records": results, "choices": dict(choices)},
        )


def verify(root, initial, prior, paths):
    roster = _roster(initial, prior, paths)
    plan = sealed_read(root / "plan.json")
    lock = sealed_read(root / "locked.json")
    if (
        plan["code"] != identity()
        or plan["config"] != roster
        or lock["plan"] != plan["artifact_sha256"]
    ):
        raise ValueError("Different locked inputs")
    records = {}
    for job in cases(paths, prior, roster["config"]):
        key, source, first, rows, requests = _inputs(job, initial)
        folder = root / key
        rec = sealed_read(folder / "record.json")
        records[key] = rec["artifact_sha256"]
        basic = {
            "plan": lock["plan"],
            "first": source["artifact_sha256"],
            "requests": content_hash(requests),
        }
        if not basic.items() <= rec.items() or ("export" in rec) != (first is not None):
            raise ValueError("Changed fitting source or request")
        if first is not None:
            result = sealed_read(folder / "fit/export.json")
            fit.verify(result, first, rows)
            pred = sealed_read(folder / "predictions.json")
            expected = {"selected": requests.keys()} if result["choice"] else {}
            if (
                rec["export"] != result["artifact_sha256"]
                or rec["choice"] != result["choice"]
                or rec["predictions"] != pred["artifact_sha256"]
                or not basic.items() <= pred.items()
                or {k: r.keys() for k, r in pred["value"].items()} != expected
            ):
                raise ValueError("Missing or changed predictions")
    if records != lock["records"]:
        raise ValueError("Missing or changed case")
    return lock


def parser():
    p = study.parser()
    p.add_argument("--initial", type=Path, required=True)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    run(a.root, a.initial, a.prior, a.paths, a.workers)
    print(verify(a.root, a.initial, a.prior, a.paths)["artifact_sha256"])
