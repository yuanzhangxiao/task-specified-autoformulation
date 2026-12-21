"""Seal the exact fitted training parents separately from the edit decisions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.curve_families import parents
from scripts.graph_release import locks, release
from scripts.phase_c_run import decision, realize


def identity():
    return {
        "source": decision.identity(),
        "reader": content_hash(Path(release.__file__).read_text()),
        "assembler": content_hash(Path(__file__).read_text()),
    }


def _one(item):
    directory, name, models, packet, info, pin = item
    tag = info["public"]
    _, rows = read_public(packet, tag)

    def take():
        saved, pool = decision.load(models / tag, info["decision"])
        if (
            saved["public"] != tag
            or saved["order"] != info["order"]
            or saved["events"] != [r["trajectory_id"] for r in rows]
        ):
            raise ValueError("Rehearsal order, roles or rows changed")
        record = pool[saved["order"][0]]
        pred = realize.predict(record, [inputs(r) for r in rows])
        if (
            len(pred) != info["forecasts"]
            or content_hash([content_hash(v) for v in pred]) != info["predicted"]
        ):
            raise ValueError("Selected parent cannot reproduce all training forecasts")
        return {"parent": record, "predicted": pred}

    folder = directory / tag
    with _lock(folder):
        key = content_hash([pin, name, info])
        value = locks.stage(folder, "snapshot", key, take)
        receipt = sealed_read(folder / "snapshot.json")["artifact_sha256"]
    print(name, info["forecasts"], value["parent"]["method"], flush=True)
    return name, {"public": tag, "snapshot": receipt, "count": info["forecasts"]}


def read_public(packet, tag):
    text, rows = release.packet(packet)
    if content_hash([text, rows]) != tag:
        raise ValueError("Training inputs differ")
    return text, rows


def freeze(directory, models, source, workers=1):
    manifest = parents.manifest(models)
    with _lock(directory):
        code = identity()
        pin = locks.pin(directory, {"archive": manifest["artifact_sha256"]}, code)
        jobs = [
            (directory, k, models, source / k, v, pin)
            for k, v in manifest["tasks"].items()
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            refs = dict(pool.map(_one, jobs))
        if code != identity():
            raise ValueError("Changed portable model implementation")
        return sealed_write(directory / "parents.json", {"plan": pin, "tasks": refs})


def index(directory):
    entry = sealed_read(directory / "parents.json")
    plan = sealed_read(directory / "plan.json")
    if (
        plan["code"] != identity()
        or plan["artifact_sha256"] != entry["plan"]
        or not plan["training_only"]
    ):
        raise ValueError("Changed model implementation or assessment data")
    return entry


def load(directory, source, name, ref):
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("Invalid task path")
    _, rows = read_public(source / name, ref["public"])
    saved = sealed_read(directory / ref["public"] / "snapshot.json")
    if saved["artifact_sha256"] != ref["snapshot"]:
        raise ValueError("Changed model snapshot")
    value = saved["value"]
    return value["parent"], rows, value["predicted"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "models", "public"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(freeze(args.root, args.models, args.public, args.workers)["artifact_sha256"])
