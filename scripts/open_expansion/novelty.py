"""Paired, single-draw prompt control without leaking operation or law names."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.curve_families import grammar
from scripts.equal_expansion import study
from scripts.graph_release import locks
from scripts.interaction_evidence import stage

from . import experiment, proposals, search

DRAW = "2"
PLAN = experiment.PLAN.with_name("PHASE_C_OPEN_EXPANSION_NOVELTY.md")
EXTRA = """

One diversity requirement. At least one of your three formulas must use
a mathematical operation beyond the incumbent vocabulary of addition,
subtraction, multiplication, division, square, cube, sine, tanh, sigmoid and
exp. Changing a weight alone does not add an operation. Choose a familiar
or creative real-valued mathematical operation that you judge appropriate
from the data. Use its conventional notation and give no prose. You have
the same freedom for your other two proposals."""


def codes():
    return {
        "base": experiment.identity(),
        "plan": content_hash(PLAN.read_text()),
        "source": content_hash(Path(__file__).read_text()),
    }


def packet(row: dict) -> dict:
    msg = proposals.packet(row)
    msg["messages"][0]["content"] += EXTRA
    return msg


def specifications(root: Path):
    summary, records = experiment.read(root / "prompts", replies=False)
    config = {"parent": summary["artifact_sha256"], "draw": DRAW}
    return records, config, codes()


def batches():
    for directory, labels in study.batches():
        if all(str(r["draw"]) == DRAW for r in labels.values()):
            yield directory, labels


def freeze(root: Path) -> dict:
    rows, setting, identity = specifications(root)
    folder = root / "novelty"
    with _lock(folder):
        pin = locks.pin(folder, setting, identity)
        index = {}
        for slug, labels in batches():
            p = folder / slug
            with _lock(p):
                sub = locks.pin(p, {"parent": pin, "slug": slug}, identity)
                requests = {
                    label: packet(rows[item["case"]]) for label, item in labels.items()
                }
                batch = stage.pin_batch(p, sub, labels, requests, worker.SAMPLING)
                index[slug] = batch["artifact_sha256"]
        return sealed_write(folder / "summary.json", {"plan": pin, "items": index})


def read(root: Path, *, replies: bool = True):
    rows, setting, identity = specifications(root)
    folder = root / "novelty"
    saved = sealed_read(folder / "summary.json")
    if (
        saved["plan"] != locks.pin(folder, setting, identity)
        or set(saved["items"]) != dict(batches()).keys()
    ):
        raise ValueError("Novelty manifest changed")
    seen = set()
    for slug, labels in batches():
        p = folder / slug
        idx = stage.read(p, identity)
        if (
            idx["tasks"] != labels
            or idx["artifact_sha256"] != saved["items"][slug]
            or sealed_read(p / "plan.json")["config"]
            != {"parent": saved["plan"], "slug": slug}
        ):
            raise ValueError("Novelty batch changed")
        main = api._load(root / "prompts" / slug / "20b")["requests"]
        now = api._load(p / "20b")["requests"]
        if replies:
            parsed, log = api._collect(p / "20b")
        for label, task in labels.items():
            key = task["case"]
            if key in seen:
                raise ValueError("Repeated pairing")
            seen.add(key)
            original = main[label]
            original["messages"][0]["content"] += EXTRA
            req = now[label]
            if (
                req != original
                or req
                != worker.request(label, **packet(rows[key]), sampling=worker.SAMPLING)
                or req["seed"] != task["seed"]
            ):
                raise ValueError("Non-prompt treatment difference")
            if not replies:
                continue
            if log[label]["status"] == "pending":
                raise ValueError("Incomplete responses")
            path = p / "20b" / "generate-responses" / (label + ".json")
            seconds = json.loads(path.read_text())["seconds"]
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError("Invalid provider time")
            forms = [parsed[label][k] for k in grammar.SLOTS] if label in parsed else []
            rows[key]["extra"] = {
                **log[label],
                "forms": forms,
                "seconds": seconds,
                "seed": task["seed"],
                "batch": slug,
                "label": label,
                "digest": api._sha(path),
            }
    if seen != set(rows):
        raise ValueError("Missing paired experiment")
    return saved, rows


def _one(arg):
    folder, key, pin, row = arg
    call = row["extra"]

    def fit():
        train = search.Training.make(row)
        return {
            "call": call,
            **{
                m: search.run_block(train, m, call["forms"])
                for m in ("20b", "combined")
            },
        }

    result = locks.stage(folder, key, content_hash([pin, key, call]), fit)
    return key, content_hash(result)


def train(root: Path, workers: int) -> dict:
    saved, rows = read(root)
    folder = root / "novelty" / "fits"
    pin = saved["artifact_sha256"]
    with _lock(folder), ProcessPoolExecutor(max_workers=workers) as pool:
        hashes = dict(pool.map(_one, [(folder, k, pin, v) for k, v in rows.items()]))
        return sealed_write(folder / "summary.json", {"plan": pin, "items": hashes})


def load(root: Path, records: dict) -> dict:
    saved, rows = read(root)
    folder = root / "novelty" / "fits"
    pin = saved["artifact_sha256"]
    training = sealed_read(folder / "summary.json")
    if training["plan"] != pin or set(training["items"]) != set(records):
        raise ValueError("Incomplete extra fits")
    for key, row in records.items():
        extra = rows[key]["extra"]
        rec = sealed_read(folder / (key + ".json"))
        if rec["plan"] != content_hash([pin, key, extra]) or training["items"][
            key
        ] != content_hash(rec["value"]):
            raise ValueError("Mismatched extra fit")
        if (
            rec["value"]["call"] != extra
            or row["decisions"][DRAW]["call"]["seed"] != extra["seed"]
        ):
            raise ValueError("Mismatched calls")
        row["extra"] = rec["value"]
    return training


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "fit"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    if args.action == "freeze":
        result = freeze(args.root)
        if read(args.root, replies=False)[0] != result:
            raise ValueError("Manifest changed")
    else:
        result = train(args.root, args.workers)
    print(result["artifact_sha256"], len(result["items"]))
