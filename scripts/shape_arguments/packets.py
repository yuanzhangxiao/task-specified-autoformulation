"""Seal the synthetic training problem, cached 20B calls and all proposal requests."""

from __future__ import annotations

import argparse
import json
import math
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.curve_families import grammar, positive
from scripts.equal_expansion import study
from scripts.graph_release import locks
from scripts.interaction_evidence import stage
from scripts.open_expansion import experiment as old
from scripts.open_expansion import profile, proposals, search

from . import operations, panel

PLAN = Path(__file__).resolve().parents[2] / "docs/PHASE_C_SHAPE_ARGUMENTS_PLAN.md"


def identity() -> dict:
    files = [
        PLAN,
        Path(__file__),
        *(Path(m.__file__) for m in (operations, panel)),
    ]
    return {
        "dependencies": old.identity(),
        "sources": {f.name: content_hash(f.read_text()) for f in files},
    }


def config() -> dict:
    size = panel.N
    return {
        "count": size,
        "train": panel.TRAIN,
        "draws": len(study.SHIFTS),
        "profile_cap": profile.BUDGET,
        "block_size": len(panel.GROUPS),
        "width": search.WIDTH,
    }


def snapshot(i: int, template: dict) -> dict:
    rows = panel.simulate(i)
    box = study.prepare_parent(template, rows, positive.RATE)
    return {"box": box, "evidence": proposals.describe(box)}


def assignment():
    """Permute independently of laws and balance 12 seeds within each batch."""
    permutation = np.random.default_rng(panel.SEED + 3).permutation(panel.N).tolist()
    for j, shift in enumerate(study.SHIFTS):
        for part, start in enumerate(range(0, panel.N, study.BATCH)):
            labels = {}
            for pos, i in enumerate(permutation[start : start + study.BATCH]):
                seed = (pos + shift) % 12
                label = f"{'p' if pos >= 12 else 'e'}{seed:02d}"
                labels[label] = {
                    "label": label,
                    "case": study.case(i),
                    "draw": j,
                    "seed": worker.SEED + seed,
                }
            yield f"rep-{j}-batch-{part}", labels


def freeze(root: Path) -> dict:
    """Only the worker files and request manifest under each 20b/ are for upload."""
    code, cfg = identity(), config()
    template = positive.make("linear")["case"]
    template["rows"] = []
    records, items, batches = {}, {}, {}
    with _lock(root):
        pin = locks.pin(root, cfg, code)
        for i in range(cfg["count"]):
            key = study.case(i)
            info = locks.stage(
                root, key, content_hash([pin, key]), partial(snapshot, i, template)
            )
            records[key] = operations.packet(info)
            items[key] = content_hash(info)
        for slug, labels in assignment():
            directory = root / slug
            with _lock(directory):
                sub = locks.pin(directory, {"study": pin, "group": slug}, code)
                requests = {k: records[v["case"]] for k, v in labels.items()}
                idx = stage.pin_batch(directory, sub, labels, requests, worker.SAMPLING)
                batches[slug] = idx["artifact_sha256"]
        return sealed_write(
            root / "summary.json", {"plan": pin, "items": items, "batches": batches}
        )


def read(root: Path, *, replies: bool) -> tuple[dict, dict]:
    """Verify training cases, seeds and provider replies in their original order."""
    code, cfg = identity(), config()
    saved = sealed_read(root / "summary.json")
    if (
        saved["plan"] != locks.pin(root, cfg, code)
        or set(saved["batches"]) != dict(assignment()).keys()
    ):
        raise ValueError("Study changed")
    records = {}
    for i in range(cfg["count"]):
        key = study.case(i)
        item = sealed_read(root / (key + ".json"))
        if item["plan"] != content_hash([saved["plan"], key]) or saved["items"][
            key
        ] != content_hash(item["value"]):
            raise ValueError("Training checkpoint changed")
        records[key] = {**item["value"], "draws": {}}
    if set(records) != set(saved["items"]):
        raise ValueError("Wrong inventory")
    for slug, labels in assignment():
        directory = root / slug
        idx = stage.read(directory, code)
        if (
            idx["tasks"] != labels
            or saved["batches"][slug] != idx["artifact_sha256"]
            or sealed_read(directory / "plan.json")["config"]
            != {"study": saved["plan"], "group": slug}
        ):
            raise ValueError("Batch changed")
        source = directory / "20b"
        requests = api._load(source)["requests"]
        if replies:
            parsed, log = api._collect(source)
        for label, item in labels.items():
            case = records[item["case"]]
            req = worker.request(
                label, **operations.packet(case), sampling=worker.SAMPLING
            )
            if req != requests[label] or req["seed"] != item["seed"]:
                raise ValueError("Mismatched request")
            if not replies:
                continue
            if log[label]["status"] == "pending":
                raise ValueError("Incomplete responses")
            path = source / "generate-responses" / (label + ".json")
            seconds = json.loads(path.read_text()).get("seconds")
            if (
                not isinstance(seconds, (int, float))
                or not math.isfinite(seconds)
                or seconds < 0
            ):
                raise ValueError("Missing request accounting")
            forms = [parsed[label][k] for k in grammar.SLOTS] if label in parsed else []
            case["draws"][str(item["draw"])] = {
                **log[label],
                "forms": forms,
                "seconds": seconds,
                "seed": item["seed"],
                "batch": slug,
                "label": label,
                "digest": api._sha(path),
            }
    if replies and any(
        len({s["seed"] for s in r["draws"].values()}) != cfg["draws"]
        for r in records.values()
    ):
        raise ValueError("Missing draws")
    return saved, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root / "prompts"
    frozen = freeze(root)
    saved, records = read(root, replies=False)
    if saved != frozen:
        raise ValueError("Round trip failed")
    print(
        json.dumps(
            {
                "sha256": saved["artifact_sha256"],
                "cases": len(records),
                "batches": len(saved["batches"]),
            }
        )
    )


if __name__ == "__main__":
    main()
