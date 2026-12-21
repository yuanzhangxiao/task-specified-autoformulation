"""Seal public-only training packets, balanced seeds and cached GPT-OSS replies."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.curve_families import (
    arity,
    grammar,
    information,
    parents,
    positive,
    prepare,
    run,
    search,
    subset_trial,
    subsets,
    tangent,
)
from scripts.graph_release import locks
from scripts.interaction_evidence import (
    challenge,
    evidence,
    geometry,
    messages,
    responses,
    stage,
    transfer,
)

from . import fit, menus, panel

SHIFTS = (0, 4, 8)
BATCH = 24
PLAN = Path(__file__).resolve().parents[2] / "docs/PHASE_C_EQUAL_EXPANSION_PLAN.md"


def identity() -> dict:
    """Bind the equation generator, prompt, training policy and solver."""
    modules = [
        panel,
        fit,
        menus,
        stage,
        geometry,
        challenge,
        transfer,
        evidence,
        messages,
        responses,
        information,
        positive,
        parents,
        prepare,
        tangent,
        run,
        search,
        subset_trial,
        subsets,
        arity,
        grammar,
        api,
        worker,
        locks,
    ]
    files = [Path(__file__), PLAN, *(Path(m.__file__) for m in modules)]
    return {f.parent.name + "/" + f.name: content_hash(f.read_text()) for f in files}


def prepare_parent(template: dict, rows: list[dict], decay: float) -> dict:
    """Fit the common affine parent using observed rows alone."""
    case = deepcopy(template)
    case["rows"] = rows
    inputs = tuple(case["contract"]["external_inputs"])
    target = case["target"]
    a, b = subsets.design(rows, target, inputs, (), decay, 1.0)
    theta = np.linalg.lstsq(a, b, rcond=None)[0]
    parameters = case["spec"]["formula"]["parameters"]
    parameters.update(zip(parameters, theta.tolist(), strict=True))
    slots, patterns, meta = parents.samples(case)
    slots.pop(target, None)
    patterns["source_bins"].pop(target, None)
    case["drivers"] = list(inputs)
    meta["source_count"] = len(slots)
    scale = float(np.std(np.concatenate([r["targets"][target] for r in rows])))
    if scale <= 0 or set(slots) != set(inputs):
        raise ValueError("Uninformative inputs or target")
    return {
        "case": case,
        "slots": slots,
        "patterns": patterns,
        "scale": scale,
        "decay": decay,
        **meta,
    }


def packet(info: dict) -> dict:
    box = info["box"]
    raw = prepare.request(box["case"], box["patterns"])
    # Same compact instruction, correcting the promise about exhaustive bindings.
    system = raw["messages"][0]
    system["content"] = system["content"].replace(
        "It will compare all legal assignments.",
        "It will compare legal assignments within a fixed search budget.",
    )
    return geometry.packet(raw, info["clue"], "guided")


def _snapshot(template: dict, i: int) -> dict:
    rows = panel.simulate(panel.draw()[i], panel.TRAIN + i, 10)
    box = prepare_parent(template, rows, positive.RATE)
    return {"box": box, "clue": geometry.describe(responses.terminal(box))}


def case(i: int) -> str:
    return f"case-{i:03d}"


def batches():
    """Permute independently of laws and balance 12 seeds within each batch."""
    permutation = np.random.default_rng(panel.SEED + 3).permutation(panel.N).tolist()
    for j, shift in enumerate(SHIFTS):
        for part, start in enumerate(range(0, panel.N, BATCH)):
            labels = {}
            for pos, i in enumerate(permutation[start : start + BATCH]):
                seed = (pos + shift) % 12
                label = f"{'p' if pos >= 12 else 'e'}{seed:02d}"
                labels[label] = {
                    "label": label,
                    "case": case(i),
                    "draw": j,
                    "seed": worker.SEED + seed,
                }
            yield f"rep-{j}-batch-{part}", labels


def freeze(root: Path) -> dict:
    """One local data checkpoint per equation. Upload only the request manifests."""
    code = identity()
    cfg = {"count": panel.N, "shifts": list(SHIFTS), "train_seed": panel.TRAIN}
    with _lock(root):
        pin = locks.pin(root, cfg, code)
        template = positive.make("linear")["case"]
        template["rows"] = []
        records, tasks = {}, {}
        for i in range(panel.N):
            key = case(i)
            entry = locks.stage(
                root, key, content_hash([pin, key]), partial(_snapshot, template, i)
            )
            records[key] = packet(entry)
            tasks[key] = content_hash(entry)
        groups = {}
        for slug, labels in batches():
            directory = root / slug
            with _lock(directory):
                setting = {"study": pin, "group": slug}
                batch_pin = locks.pin(directory, setting, code)
                requests = {tag: records[t["case"]] for tag, t in labels.items()}
                batch = stage.pin_batch(
                    directory, batch_pin, labels, requests, worker.SAMPLING
                )
                groups[slug] = batch["artifact_sha256"]
        return sealed_write(
            root / "summary.json", {"plan": pin, "items": tasks, "batches": groups}
        )


def read(root: Path, *, replies: bool = True) -> tuple[dict, dict]:
    """Reconstruct the complete request-to-case mapping before using any proposals."""
    code = identity()
    saved = sealed_read(root / "summary.json")
    cfg = {"count": panel.N, "shifts": list(SHIFTS), "train_seed": panel.TRAIN}
    if (
        saved["plan"] != locks.pin(root, cfg, code)
        or set(saved["batches"]) != dict(batches()).keys()
    ):
        raise ValueError("Different study or missing batch")
    records = {}
    for i in range(panel.N):
        key = case(i)
        entry = sealed_read(root / (key + ".json"))
        if entry["plan"] != content_hash([saved["plan"], key]) or saved["items"][
            key
        ] != content_hash(entry["value"]):
            raise ValueError("Changed training observations")
        records[key] = {**entry["value"], "draws": {}}
    if set(records) != set(saved["items"]):
        raise ValueError("Changed equation roster")
    for slug, labels in batches():
        directory = root / slug
        index = stage.read(directory, code)
        if (
            saved["batches"][slug] != index["artifact_sha256"]
            or index["tasks"] != labels
            or sealed_read(directory / "plan.json")["config"]
            != {"study": saved["plan"], "group": slug}
        ):
            raise ValueError("Changed pairing or batch")
        requests = api._load(directory / "20b")["requests"]
        responses_ = run.suggestions(directory, index) if replies else {}
        for label, item in labels.items():
            row = records[item["case"]]
            expected = worker.request(label, **packet(row), sampling=worker.SAMPLING)
            if expected != requests[label] or expected["seed"] != item["seed"]:
                raise ValueError("Unexpected information or sampling seed")
            if replies:
                receipt = directory / "20b/generate-responses" / (label + ".json")
                seconds = json.loads(receipt.read_text()).get("seconds")
                row["draws"][str(item["draw"])] = {
                    **responses_[label],
                    "seed": item["seed"],
                    "seconds": seconds,
                    "batch": slug,
                    "label": label,
                }
    if replies and any(
        len({s["seed"] for s in r["draws"].values()}) != len(SHIFTS)
        for r in records.values()
    ):
        raise ValueError("Incomplete set of seeds")
    return saved, records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    frozen = freeze(args.root)
    checked, _ = read(args.root, replies=False)
    if frozen != checked:
        raise RuntimeError("Manifest changed")
    print(checked["artifact_sha256"], len(checked["items"]), len(checked["batches"]))
