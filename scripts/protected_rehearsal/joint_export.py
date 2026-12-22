"""Archive the combined sensitivity study separately and replay it after extraction."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.phase_c_run import portable
from scripts.shape_screen import assemble

from . import audit, deliver, detached, joint, predict

FOLDER = "joint_export"


def identity():
    return {
        "file": detached._digest(Path(__file__)),
        "replay": detached.identity(),
        "audit": audit.identity(),
        "archive": detached._digest(Path(deliver.__file__)),
        "materialize": detached._digest(Path(portable.__file__)),
    }


def _write(root, dest, item, decision, revision):
    tag = item["public"]
    src, target = root / "models" / tag, dest / tag
    snapshot = portable._materialize(src / "base", target / "base", item["original"])
    payload, _, _, _ = predict.load(src, item["selection"])
    if payload["base"] != snapshot["artifact_sha256"]:
        raise ValueError("Selection base changed")
    if bool(decision) != bool(payload["primary"]):
        raise ValueError("Unexpected adapter in joint delivery")
    payload.pop("artifact_sha256")
    payload["revision"] = revision
    if decision:
        payload.update(primary=decision["rule"], graph=decision["graph"])
    selection = sealed_write(target / "selection.json", payload)
    return item | {"selection": selection["artifact_sha256"]}


def _issue(directory, selection, requests, out, pin):
    """Run with schedules only, one event at a time in reverse order."""
    choice = predict.load(directory, selection)
    results = []
    with _lock(out):
        for i in range(len(requests) - 1, -1, -1):
            event = requests[i]
            item = locks.stage(
                out,
                f"event-{i}",
                content_hash([pin, selection, event]),
                lambda e=event: predict.one(*choice, e),
            )
            if item["design"] != content_hash(event):
                raise ValueError("Changed forecast input")
            results.append(item)
    return results[::-1]


def verify(rows, given, expected, scales):
    if not rows or len(rows) != len(given):
        raise ValueError("Incomplete replay")
    if any(q["fallback"] for q in given):
        raise ValueError("Unexpected numerical fallback on an archived event")
    scored = audit._score(rows, [q["predicted"] for q in given], scales)
    reference = expected["events"]
    if reference.keys() != scored["events"].keys() or len(reference) != len(rows):
        raise ValueError("Different event identities")
    gaps = []
    for name, errors in scored["events"].items():
        if reference[name].keys() != errors.keys() or not errors:
            raise ValueError("Different output identities")
        gaps.extend(abs(v - reference[name][k]) for k, v in errors.items())
    if not all(math.isfinite(g) and g <= 1e-10 for g in gaps):
        raise ArithmeticError("Archived event scores differ from original selection")
    return {
        "events": len(rows),
        "mean": scored["nmse"],
        "digest": content_hash(given),
        "max_error_gap": max(gaps),
    }


def export(root: Path, public: Path, workers: int):
    if workers < 1:
        raise ValueError("Need a positive worker count")
    refs, ledger, models, _ = deliver.index(root)
    decisions = joint.read(root, refs, ledger)
    source = sealed_read(root / joint.FOLDER / "manifest.json")
    cfg = {
        "primary_models": models["artifact_sha256"],
        "joint": source["artifact_sha256"],
    }
    folder = root / FOLDER
    cold.separate(folder, [public])
    with _lock(folder):
        code = identity()
        pin = locks.pin(folder, cfg, code)
        entries = {
            name: _write(root, folder, item, decisions[name], source["tasks"][name])
            for name, item in models["tasks"].items()
        }
        bundle = sealed_write(folder / "manifest.json", {"plan": pin, "tasks": entries})
        path = deliver.archive(folder, bundle)
        copy = folder / "unpacked"
        detached.unpack(path, copy, bundle)
        requests, events = {}, {}
        for name, item in entries.items():
            tag = item["public"]
            _, rows = assemble.read_public(public / name, tag)
            events[name] = rows
            requests[name] = (
                copy / tag,
                item["selection"],
                [inputs(r) for r in rows],
                folder / "issued" / tag,
                pin,
            )
        issued = execute(_issue, requests, workers)
        tasks = {}
        for name, item in entries.items():
            tag = item["public"]
            data = sealed_read(copy / tag / "selection.json")
            if decisions[name] is None:
                stats = sealed_read(root / "audit" / tag / "verification.json")
                if (
                    stats["artifact_sha256"]
                    != sealed_read(root / "audit/manifest.json")["receipts"][name]
                ):
                    raise ValueError("Unverified original fallback")
                expected = stats["value"]["reports"]["final"]
            else:
                expected = decisions[name]["report"]
            tasks[name] = verify(events[name], issued[name], expected, data["scales"])
        if code != identity() or source != sealed_read(
            root / joint.FOLDER / "manifest.json"
        ):
            raise ValueError("Change during joint archive audit")
        return sealed_write(
            folder / "verified.json",
            {
                "plan": pin,
                "source": cfg,
                "tasks": tasks,
                "archive": detached._digest(path),
                "models": len(tasks),
                "events": sum(q["events"] for q in tasks.values()),
                "mean": fmean(q["mean"] for q in tasks.values()),
            },
        )


def read(root: Path, origins: dict):
    folder = root / FOLDER
    given = {"primary_models": origins["models"], "joint": origins["joint"]}
    data = sealed_read(folder / "verified.json")
    archive = folder / "MODELS.zip"
    if (
        data["source"] != given
        or cold.check_plan(folder, given, identity()) != data["plan"]
        or data["archive"] != detached._digest(archive)
    ):
        raise ValueError("Different joint archive")
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--public", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    result = export(args.root, args.public, args.workers)
    print({k: result[k] for k in ("models", "events", "mean", "archive")})
