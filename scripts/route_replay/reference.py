"""Reuse the exact frozen historical decision, with ordered numerical-only recovery."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.protected_rehearsal import detached, predict

from . import api, archive, parents, routes, study


def identity() -> dict:
    return parents.identity() | {"reference.py": ids.sha(Path(__file__))}


def same_decision(fresh: dict, raw: dict) -> None:
    """Require exact numerical outcomes, model, executable route and review."""
    keys = (
        "design",
        "method",
        "model",
        "primary",
        "fallback",
        "predicted",
        "flags",
        "gap",
        "failure",
    )
    if content_hash([fresh.get(k) for k in keys]) != content_hash(
        [raw.get(k) for k in keys]
    ) or fresh["review_digest"] != content_hash(raw["review"]):
        raise ValueError("Numerical forecast or actual path differs from issued record")


def _restore(
    job: study.Job,
    parent: dict,
    origin: Path,
    dest: Path,
    rows: list,
    registration: dict,
) -> dict:
    """Recover an aborted export only with a positively verified mixed history."""
    ref = job.receipt
    item = ids.read(origin / "base/recommendation.json", parent["decision"])
    selection, budget = archive.selection(job, item, registration, rows)
    if budget != parent["budget"]:
        raise ValueError("Historical effort changed")
    if ref["model"] is not None:
        raw = ids.read(job.path / "method/method.json", ref["model"])
        entry = raw["manifest"]["tasks"]["packet"]
        with TemporaryDirectory(dir=dest) as scratch:
            detached.unpack(
                job.path / "method/MODELS.zip", Path(scratch), raw["manifest"]
            )
            package = Path(scratch) / entry["public"]
            saved = ids.read(package / "selection.json", entry["selection"])
            if saved[ids.DIGEST] != content_hash(selection):
                raise ValueError("Historical selection differs from model archive")
            archive.copy_models(package / "base", dest / "base", item)
    else:
        if (
            parent["kind"] != "numerical_only"
            or selection["primary"] is not None
            or budget["slots"]
            or not any(e["fallback"] for e in parent["events"])
        ):
            raise ValueError("Unqualified recovery of an incomplete experiment")
        archive.copy_models(origin / "base", dest / "base", item)
    return ids.write(dest / "selection.json", selection)


def _new(job: study.Job, source: Path, parent: dict, dest: Path, pin: str) -> dict:
    _, rows, registration = study.packet(job)
    rule = _restore(job, parent, source, dest, rows, registration)
    bundle = predict.load(dest, rule[ids.DIGEST])
    saved, item, _, _ = bundle
    if (
        saved != rule
        or item[ids.DIGEST] != parent["decision"]
        or item["public"] != parent["public"]
        or item["order"] != parent["order"]
    ):
        raise ValueError("Different base for archived decision")
    events = [
        routes.revised(bundle, inputs(row), allowed=parent["kind"] == "equation")
        for row in rows
    ]
    old = job.receipt["model"]
    if old is not None:
        folder = job.path / "fit/run/connected"
        check = ids.read(folder / "verified.json", job.receipt["verification"])
        baseline = check["tasks"]["packet"]
        original = [
            sealed_read(folder / "issued" / item["public"] / f"event-{i}.json")["value"]
            for i in range(len(rows))
        ]
        if (
            len(rows) != baseline["events"]
            or content_hash(original) != baseline["digest"]
        ):
            raise ValueError("Different training event history")
        for row, expected in zip(events, original, strict=True):
            same_decision(row, expected)
    body = parents.envelope(
        dest,
        item,
        rows,
        events,
        {k: v for k, v in saved.items() if k != ids.DIGEST},
        job.receipt["formal"],
    )
    if saved["primary"] is None and any(
        body[k] != parent[k] for k in ("events", "predicted")
    ):
        raise ValueError("Changed unrevised numerical forecasts")
    if parent["kind"] == "equation" and any(r["fallback"] for r in events):
        raise ValueError("Revised equation did not replay all fitting events")
    return ids.write(
        dest / "reference.json",
        body
        | {
            "stage": "reference",
            "parent": parent[ids.DIGEST],
            "plan": pin,
            "kind": parent["kind"],
            "budget": parent["budget"],
            "history": parent["history"],
            "training": parent["training"],
            "historical_model": old,
            "provenance": "archived" if old else "recovered_numerical_order",
            "historical_failure": job.receipt["failure"],
        },
    )


def _job(args: tuple[study.Job, Path, str, Path, str]) -> dict:
    job, source, expected, dest, pin = args
    parent = api.load_parent(source, expected)
    if (
        parent["history"] != job.receipt[ids.DIGEST]
        or parent["portable"] != job.portable
    ):
        raise ValueError("Different parent source")
    key = content_hash([pin, expected])
    with _lock(dest):
        receipt = dest / "receipt.json"
        if receipt.exists():
            saved = sealed_read(receipt)
            if saved["plan"] != key:
                raise ValueError("Changed reference export plan")
        else:
            out = _new(job, source, parent, dest, key)
            saved = ids.write(receipt, {"plan": key, "reference": out[ids.DIGEST]})
        data, _ = api._read(dest, saved["reference"])
        if (
            data["plan"] != key
            or data["parent"] != expected
            or data["decision"] != parent["decision"]
            or data["historical_model"] != job.receipt["model"]
        ):
            raise ValueError("Mismatched historical export")
        api.training(dest, saved["reference"], job.path / "fit/compiled/packet")
        print("verified control", data["public"][:12], data["provenance"], flush=True)
        return parents.summary(data) | {
            "parent": expected,
            "provenance": data["provenance"],
        }


def build(
    pilot: Path,
    root: Path,
    protocol: Path,
    expected: str,
    parents_pin: str,
    workers: int = 1,
) -> dict:
    roster = study.roster(pilot, protocol, expected)
    source, dest = root / "parents", root / "reference"
    original = ids.read(source / "manifest.json", parents_pin)
    if (
        workers < 1
        or original["protocol"] != expected
        or original["tasks"].keys() != roster.keys()
        or root.resolve().is_relative_to(pilot.resolve())
        or pilot.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Different parent roster, worker count or unsafe output")
    code = identity()
    with _lock(dest):
        plan = locks.pin(dest, {"parents": parents_pin, "protocol": expected}, code)
        args = [
            (job, source / k, original["tasks"][k]["parent"], dest / k, plan)
            for k, job in roster.items()
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            items = dict(zip(roster, pool.map(_job, args), strict=True))
        if code != identity() or roster != study.roster(pilot, protocol, expected):
            raise ValueError("Changed source or receipt roster during export")
        return ids.write(
            dest / "manifest.json",
            {
                "plan": plan,
                "protocol": expected,
                "parents": parents_pin,
                "tasks": items,
            },
        )


if __name__ == "__main__":
    parser = parents.parser()
    parser.description = __doc__
    parser.add_argument("--parents-pin", required=True)
    print(build(**vars(parser.parse_args()))[ids.DIGEST])
