"""Freeze the complete roster of pre-revision parents and their ordered routes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.formal_task import Task
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import forecast
from scripts.graph_release import locks
from scripts.phase_c_run import portable

from . import api, archive, study


def identity() -> dict:
    return api.identity() | {
        p.name: ids.sha(p)
        for p in (Path(__file__), Path(archive.__file__), Path(study.__file__))
    }


def envelope(
    path: Path,
    item: dict,
    rows: list[dict],
    results: list[dict],
    rule: dict,
    formal: dict,
) -> dict:
    """Bind scientific eligibility separately from the actual numerical forecasts."""
    selection = ids.write(path / "selection.json", rule)[ids.DIGEST]
    contract = forecast.binding(Task.model_validate(formal), item["public"], selection)
    files = ["selection.json", *("base/" + f for f in portable._names(item))]
    metadata = []
    for row, result in zip(rows, results, strict=True):
        record = {k: v for k, v in result.items() if k != "predicted"}
        metadata.append(
            record
            | {
                "trajectory_id": row["trajectory_id"],
                "curve": content_hash(result["predicted"]),
            }
        )
    return {
        "version": api.FORMAT,
        "api": api.identity(),
        "decision": item[ids.DIGEST],
        "selection": selection,
        "public": item["public"],
        "binding": contract,
        "names": contract["names"],
        "order": item["order"],
        "events": metadata,
        "predicted": [r["predicted"] for r in results],
        "files": {f: ids.sha(path / f) for f in files},
    }


def _new(job: study.Job, dest: Path, pin: str) -> dict:
    text, rows, reg = study.packet(job)
    item, record, proof, kind, results = archive.construction(
        job, dest, text, rows, reg
    )
    final, budget = archive.selection(job, item, reg, rows)
    # Only include the unchanged first decision in the parent executable.
    # The old revision contributes historical costs and no fitted child values.
    first = final | {
        "primary": None,
        "revision": item[ids.DIGEST],
        "graph": item["reviews"][item["order"][0]],
    }
    payload = envelope(dest, item, rows, results, first, job.receipt["formal"])
    return ids.write(
        dest / "parent.json",
        payload
        | {
            "stage": "parent",
            "plan": pin,
            "kind": kind,
            "record": record,
            "proof": proof,
            "budget": budget,
            "history": job.receipt[ids.DIGEST],
            "portable": job.portable,
            "training": reg["tasks"]["packet"]["original_training"],
        },
    )


def summary(data: dict) -> dict:
    return {
        data["stage"]: data[ids.DIGEST],
        "selection": data["selection"],
        "kind": data["kind"],
        "public": data["public"],
        "decision": data["decision"],
        "count": len(data["events"]),
        "fallbacks": sum(e["fallback"] for e in data["events"]),
    }


def _job(args: tuple[study.Job, Path, str]) -> dict:
    job, dest, pin = args
    with _lock(dest):
        key = content_hash([pin, job.receipt[ids.DIGEST], job.portable])
        path = dest / "receipt.json"
        if path.exists():
            saved = sealed_read(path)
            _, rows, reg = study.packet(job)
            src = job.path / "fit/run/construction/portable"
            portable_ref = ids.read(src / "manifest.json", job.portable)["tasks"][
                "packet"
            ]
            frozen = ids.read(
                src / portable_ref["public"] / "recommendation.json",
                portable_ref["decision"],
            )
            _, logs = archive.selection(job, frozen, reg, rows)
        else:
            data = _new(job, dest, key)
            saved = ids.write(path, {"plan": key, "parent": data[ids.DIGEST]})
            logs = data["budget"]
        data = api.load_parent(dest, saved["parent"])
        if (
            saved["plan"] != key
            or data["plan"] != key
            or data["history"] != job.receipt[ids.DIGEST]
            or data["portable"] != job.portable
            or data["budget"] != logs
        ):
            raise ValueError("Attempted to reuse another job or code version")
        api.training(dest, saved["parent"], job.path / "fit/compiled/packet")
    print("verified parent", data["public"][:12], data["kind"], flush=True)
    return summary(data)


def build(
    pilot: Path, root: Path, protocol: Path, expected: str, workers: int = 1
) -> dict:
    """Replay immutable fit jobs. On restart, verify each complete package first."""
    if (
        workers < 1
        or root.resolve().is_relative_to(pilot.resolve())
        or pilot.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Positive workers and a separate destination are required")
    jobs = study.roster(pilot, protocol, expected)
    out = root / "parents"
    code = identity()
    with _lock(out):
        plan = locks.pin(out, {"protocol": expected}, code)
        args = [(job, out / k, plan) for k, job in jobs.items()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = dict(zip(jobs, pool.map(_job, args), strict=True))
        if code != identity() or jobs != study.roster(pilot, protocol, expected):
            raise ValueError("Study or replay sources changed")
        return ids.write(
            out / "manifest.json",
            {"plan": plan, "protocol": expected, "tasks": results},
        )


def parser() -> argparse.ArgumentParser:
    arg = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "root", "protocol"):
        arg.add_argument("--" + name, type=Path, required=True)
    arg.add_argument("--expected", required=True)
    arg.add_argument("--workers", type=int, default=1)
    return arg


if __name__ == "__main__":
    print(build(**vars(parser().parse_args()))[ids.DIGEST])
