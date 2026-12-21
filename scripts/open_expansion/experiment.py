"""Seal the synthetic training problem, cached 20B calls and all training decisions."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.curve_families import grammar, positive
from scripts.equal_expansion import study
from scripts.graph_release import locks
from scripts.interaction_evidence import stage

from . import design, formula, profile, proposals, search, simulator

PLAN = Path(__file__).resolve().parents[2] / "docs/PHASE_C_OPEN_EXPANSION_PLAN.md"


def identity() -> dict:
    files = [
        PLAN,
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (design, formula, profile, proposals, search, simulator)
        ),
    ]
    return {
        "dependencies": study.identity(),
        "sources": {f.name: content_hash(f.read_text()) for f in files},
    }


def config() -> dict:
    size = simulator.N_BLOCKS * len(simulator.GROUPS)
    if size != study.panel.N:
        raise ValueError("Mismatched training manifest size")
    return {
        "count": size,
        "train": simulator.TRAIN,
        "draws": len(study.SHIFTS),
        "profile_cap": profile.BUDGET,
        "blocks": search.BLOCKS,
        "width": search.WIDTH,
    }


def snapshot(i: int, template: dict) -> dict:
    rows = simulator.simulate(i)
    box = study.prepare_parent(template, rows, positive.RATE)
    return {"box": box, "evidence": proposals.describe(box)}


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
            records[key] = proposals.packet(info)
            items[key] = content_hash(info)
        for slug, labels in study.batches():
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
        or set(saved["batches"]) != dict(study.batches()).keys()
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
    for slug, labels in study.batches():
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
                label, **proposals.packet(case), sampling=worker.SAMPLING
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


def _fit(arg: tuple) -> tuple[str, str]:
    root, pin, key, record = arg
    folder = root / key
    with _lock(folder):
        train = search.Training.make(record)
        d = locks.stage(
            folder,
            "deterministic",
            pin,
            lambda: {
                "blocks": [
                    search.run_block(train, "deterministic", [], j)
                    for j in range(search.BLOCKS)
                ]
            },
        )["blocks"]
        chosen = {}
        for k, entry in record["draws"].items():
            policy = content_hash([pin, content_hash(d), entry, k])

            def evaluate(reply=entry):
                llm = search.run_block(train, "20b", reply["forms"])
                both = search.run_block(train, "combined", reply["forms"])
                final = search.compare(d, llm, both, reply["seconds"])
                return {"call": reply, "20b": llm, "combined": both, "choices": final}

            chosen[k] = content_hash(locks.stage(folder, "draw-" + k, policy, evaluate))
        return key, content_hash([pin, content_hash(d), chosen])


def train(root: Path, workers: int, *, replies: bool) -> dict:
    """A failed worker can be resumed from the last completed case or draw."""
    saved, records = read(root / "prompts", replies=replies)
    folder = root / "fits"
    with _lock(folder):
        pin = locks.pin(folder, {"study": saved["artifact_sha256"]}, identity())
        args = [
            (folder, content_hash([pin, saved["items"][k], k]), k, v)
            for k, v in records.items()
        ]
        results = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, result in pool.map(_fit, args):
                results[key] = result
                print(key, "sealed", flush=True)
        fn = "choices" if replies else "deterministic"
        return sealed_write(folder / (fn + ".json"), {"plan": pin, "items": results})


def load(root: Path) -> tuple[dict, dict]:
    """Require the complete fitted inventory before admitting any future schedules."""
    saved, records = read(root / "prompts", replies=True)
    folder = root / "fits"
    pin = locks.pin(folder, {"study": saved["artifact_sha256"]}, identity())
    result = sealed_read(folder / "choices.json")
    if result["plan"] != pin or set(records) != set(result["items"]):
        raise ValueError("Missing training decision")
    for k, row in records.items():
        sub = content_hash([pin, saved["items"][k], k])
        d = sealed_read(folder / k / "deterministic.json")
        if d["plan"] != sub:
            raise ValueError("Wrong deterministic training plan")
        blocks = d["value"]["blocks"]
        decisions = {}
        for i, reply in row["draws"].items():
            rec = sealed_read(folder / k / ("draw-" + i + ".json"))
            value = rec["value"]
            if (
                rec["plan"] != content_hash([sub, content_hash(blocks), reply, i])
                or value["call"] != reply
            ):
                raise ValueError("Training response changed")
            replay = search.compare(
                blocks, value["20b"], value["combined"], reply["seconds"]
            )
            if replay != value["choices"]:
                raise ValueError("Changed budget or decision")
            decisions[i] = value
        if result["items"][k] != content_hash(
            [
                sub,
                content_hash(blocks),
                {i: content_hash(v) for i, v in decisions.items()},
            ]
        ):
            raise ValueError("Training manifest mismatch")
        row.update(blocks=blocks, decisions=decisions)
    return result, records


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "deterministic", "fit", "verify"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    if args.action == "freeze":
        result = freeze(args.root / "prompts")
        if result != read(args.root / "prompts", replies=False)[0]:
            raise RuntimeError("Different manifest")
    elif args.action == "verify":
        result, _ = load(args.root)
    else:
        result = train(args.root, args.workers, replies=args.action == "fit")
    print(result["artifact_sha256"], len(result["items"]))


if __name__ == "__main__":
    main()
